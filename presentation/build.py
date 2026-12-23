#!/usr/bin/env python3
"""Final presentation: HTML slides with inline SVG charts, printed to presentation.pdf by Chromium.

Chart values are read from results/timings/, so rerunning this after new measurements updates
the charts (the sentences around them are written by hand; reread them). Needs the sw401
environment, the extracted dataset (one photo is used as the example) and chromium.

Usage: python presentation/build.py        -> build/presentation.html, presentation.pdf
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
T = REPO / "results" / "timings"
RAW = REPO / "data" / "raw" / "CUB_200_2011"
EXAMPLE = "4202"  # a Blue Jay

INK, INK2, GRID, AXIS = "#14202e", "#53606e", "#e3e7ec", "#aab3bd"
SERIAL, OMP, MPI, HADOOP = "#7a848f", "#257de0", "#f47230", "#00b894"  # one colour per model, everywhere
SETS = ["100MB", "500MB", "full"]


# ------------------------------------------------------------------ data
def rows(path: str) -> list[dict]:
    with open(T / path, newline="") as f:
        return list(csv.DictReader(f))


def median(path: str, fn, **where) -> float:
    vals = [fn(r) for r in rows(path) if all(r[k] == str(v) for k, v in where.items())]
    if not vals:
        sys.exit(f"no rows in {path} for {where}")
    return statistics.median(vals)


def compute(r: dict) -> float:
    return float(r["t_pass1"]) + float(r["t_merge"]) + float(r["t_pass2"])


def total(r: dict) -> float:
    return float(r["t_total"])


# ------------------------------------------------------------------ svg helpers
def text(x, y, s, size=17, fill=INK2, anchor="start", weight=400, extra="") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {extra}>{s}</text>')


def line(x1, y1, x2, y2, stroke=GRID, w=1.0, extra="") -> str:
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{w}" {extra}/>'


def series(pts, color, markers=True) -> str:
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    out = f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>'
    if markers:
        out += "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{color}" stroke="#fff" stroke-width="2"/>' for x, y in pts)
    return out


def svg(w, h, body, label) -> str:
    return f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{label}">{body}</svg>'


def scaling_chart(curves, xlabel="threads or processes", w=690, h=500) -> str:
    """Speedup against workers (1, 2, 4, 8), ideal line dashed. curves: (name, colour, values, label dy)."""
    L, R, TOP, B = 52, 178, 16, 56
    X = lambda p: L + (p - 1) / 7 * (w - L - R)  # noqa: E731
    Y = lambda s: h - B - s / 8 * (h - TOP - B)  # noqa: E731
    o = ""
    for s in (0, 2, 4, 6, 8):
        o += line(L, Y(s), X(8), Y(s), AXIS if s == 0 else GRID) + text(L - 12, Y(s) + 6, f"{s}×" if s else "0", anchor="end")
    for p in (1, 2, 4, 8):
        o += text(X(p), h - B + 26, p, anchor="middle")
    o += text((L + X(8)) / 2, h - 6, xlabel, anchor="middle")
    o += line(X(1), Y(1), X(8), Y(8), INK2, 1.5, 'stroke-dasharray="6 4"') + text(X(8) + 14, Y(8) + 6, "ideal 8×")
    for name, color, vals, dy in curves:
        pts = [(X(p), Y(v)) for p, v in zip((1, 2, 4, 8), vals)]
        o += series(pts, color)
        o += text(X(8) + 14, pts[-1][1] + 6 + dy, f'<tspan font-weight="650">{vals[-1]:.2f}×</tspan> {name}', fill=INK)
    return svg(w, h, o, "Speedup against number of threads or processes")


def compare_chart(data, w=690, h=500) -> str:
    """End-to-end time against input size, log-log. data: (name, colour, values, label dy)."""
    size = [100.4, 500.5, 6046.1]
    L, R, TOP, B = 66, 190, 16, 62
    X = lambda m: L + 14 + math.log(m / size[0]) / math.log(size[-1] / size[0]) * (w - L - R - 14)  # noqa: E731
    Y = lambda t: h - B - (math.log10(t) + 2) / 4.5 * (h - TOP - B)  # noqa: E731
    o = ""
    for t, s in ((0.01, "0.01 s"), (0.1, "0.1 s"), (1, "1 s"), (10, "10 s"), (100, "100 s")):
        o += line(L, Y(t), X(size[-1]), Y(t), AXIS if t == 0.01 else GRID) + text(L - 10, Y(t) + 6, s, anchor="end")
    for m, s in zip(size, ("100 MB", "500 MB", "full, 5.9 GiB")):
        o += text(X(m), h - B + 26, s, anchor="middle")
    o += text((L + X(size[-1])) / 2, h - 6, "input size (both axes logarithmic)", anchor="middle")
    for name, color, vals, dy in data:
        pts = [(X(m), Y(v)) for m, v in zip(size, vals)]
        v = vals[-1]
        o += series(pts, color)
        o += text(pts[-1][0] + 14, pts[-1][1] + 6 + dy,
                  f'<tspan font-weight="650">{v:.0f} s</tspan> {name}' if v >= 100 else
                  f'<tspan font-weight="650">{v:.1f} s</tspan> {name}', fill=INK)
    return svg(w, h, o, "Run time against input size for Hadoop, serial, OpenMP and MPI")


def failure_chart(w=1150, h=400) -> str:
    d = json.loads((T / "phase3" / "failure.json").read_text())
    tl, kill, end = d["timeline"], d["killed_at_s"], float(d["job"].get("elapsed_s", 187.3))
    L, R = 60, 20
    X = lambda t: L + t / 200 * (w - L - R)  # noqa: E731
    o = ""
    for top, ph, key, ymax, ticks, color, title in (
        (34, 150, "map_progress", 100, (0, 50, 100), OMP, "Map progress (%)"),
        (238, 110, "under_replicated", 40, (0, 20, 40), MPI, "HDFS blocks missing a replica (of 63)"),
    ):
        Y = lambda v: top + ph - v / ymax * ph  # noqa: B023, E731
        o += text(L, top - 14, title, fill=INK, weight=600)
        for v in ticks:
            o += line(L, Y(v), w - R, Y(v), AXIS if v == 0 else GRID) + text(L - 10, Y(v) + 6, v, anchor="end")
        o += line(X(kill), top, X(kill), top + ph, INK2, 1.5, 'stroke-dasharray="6 4"')
        o += line(X(end), top, X(end), top + ph, INK2, 1.5, 'stroke-dasharray="6 4"')
        pts = [(X(p["t"]), Y(p[key])) for p in tl]
        o += series(pts, color, markers=False)
    o += text(X(kill) + 10, 56, f"worker stopped, {kill:.0f} s")
    o += text(X(end) - 8, 174, f"job finished, {end:.0f} s", anchor="end")
    o += text(X(kill) + 10, 104, "nothing happens until the timeout", fill=INK)
    o += text(X(62), 175, "finished maps are lost and redone", fill=INK)
    o += text(X(100), 264, "39 blocks down to one copy", anchor="middle", fill=INK)
    for t in (0, 50, 100, 150, 200):
        o += text(X(t), 374, t, anchor="middle")
    o += text(X(100), 396, "seconds since the job was submitted", anchor="middle")
    return svg(w, h, o, "Failure experiment: map progress and under-replicated blocks over time")


def hbars(items, w, unit_fmt, label_w=190, row=54, bar=24, vmax=None) -> str:
    """Horizontal bars. items: (label, value, colour)."""
    vmax = vmax or max(v for _, v, _ in items)
    span, o = w - label_w - 120, ""
    for i, (name, v, color) in enumerate(items):
        y, bw = i * row + 10, max(v / vmax * span, 2)
        r = min(4, bw / 2)
        o += text(label_w - 14, y + bar / 2 + 6, name, anchor="end", fill=INK, size=18)
        o += (f'<path d="M{label_w},{y} h{bw - r:.1f} q{r},0 {r},{r} v{bar - 2 * r} q0,{r} -{r},{r} h-{bw - r:.1f} z" fill="{color}"/>')
        o += text(label_w + bw + 10, y + bar / 2 + 6, unit_fmt(v), fill=INK, weight=650, size=18)
    h = len(items) * row
    o += line(label_w, 2, label_w, h - 10, AXIS)
    return svg(w, h, o, ", ".join(f"{n}: {unit_fmt(v)}" for n, v, _ in items))


# ------------------------------------------------------------------ diagrams
ARROW = ('<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
         f'<path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/></marker></defs>')


def box(x, y, w, h, title, sub="", fill="#f1f4f8") -> str:
    o = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}"/>'
    cy = y + h / 2 + 6
    if sub:
        return o + text(x + w / 2, cy - 11, title, 18, INK, "middle", 650) + text(x + w / 2, cy + 13, sub, 16, INK2, "middle")
    return o + text(x + w / 2, cy, title, 18, INK, "middle", 650)


def arrow(x1, y1, x2, y2) -> str:
    return line(x1, y1, x2, y2, INK2, 1.75, 'marker-end="url(#a)"')


def mpi_diagram() -> str:
    o, cols = ARROW, [(0, "Rank 0"), (300, "Rank 1"), (600, "Rank 2"), (900, "Rank P−1")]
    o += text(870, 132, "…", 24, INK2, "middle")
    o += box(0, 0, 240, 64, "Rank 0", "reads the index")
    o += arrow(240, 32, 298, 32)
    o += '<rect x="300" y="0" width="840" height="64" rx="4" fill="#f1f4f8"/>'
    o += text(720, 38, "MPI_Send: one block of records for each rank", 18, INK, "middle", 650)
    for x, name in cols:
        o += arrow(x + 120, 64, x + 120, 92)
        o += box(x, 94, 240, 64, f"{name}: pass 1", "own pixels, own sums")
        o += arrow(x + 120, 158, x + 120, 186)
        o += arrow(x + 120, 234, x + 120, 262)
        o += box(x, 264, 240, 64, f"{name}: pass 2", "normalize own images")
        o += arrow(x + 120, 328, x + 120, 356)
    o += arrow(240, 32, 298, 32)
    o += f'<rect x="0" y="188" width="1140" height="46" rx="4" fill="{MPI}" fill-opacity="0.16"/>'
    o += text(570, 217, "MPI_Allreduce: seven integers per rank, the only barrier", 18, INK, "middle", 650)
    o += '<rect x="0" y="358" width="1140" height="46" rx="4" fill="#f1f4f8"/>'
    o += text(570, 387, "MPI_Gatherv: checksums and timings back to rank 0", 18, INK, "middle", 650)
    return svg(1140, 406, o, "MPI data flow from rank 0 through pass 1, Allreduce, pass 2 and Gatherv")


def hadoop_diagram() -> str:
    g = "#d9f4ee"
    o = ARROW
    o += box(0, 96, 180, 88, "HDFS", "63 blocks, 2 copies")
    o += text(230, 20, "Job 1: statistics", 18, INK, weight=650)
    o += arrow(180, 122, 228, 78)
    o += box(230, 40, 230, 72, "Mapper", "resize, emit sums", g) + arrow(460, 76, 508, 76)
    o += box(510, 40, 200, 72, "Combiner", "add up per task", g) + arrow(710, 76, 778, 76)
    o += text(744, 62, "shuffle", 15, INK2, "middle")
    o += box(780, 40, 170, 72, "Reducer", "add up per key", g) + arrow(950, 76, 998, 76)
    o += box(1000, 40, 150, 72, "Mean, std", "603 keys")
    o += text(230, 184, "Job 2: normalization, map only", 18, INK, weight=650)
    o += arrow(180, 158, 228, 232)
    o += box(230, 204, 720, 72, "Mapper", "normalize each image, emit two checksums", g) + arrow(950, 240, 998, 240)
    o += box(1000, 204, 150, 72, "Checksums", "11,787 images")
    o += f'<path d="M1075,112 V158 H860 V202" fill="none" stroke="{INK2}" stroke-width="1.75" marker-end="url(#a)"/>'
    o += text(968, 150, "sent to every task", 15, INK2, "middle")
    return svg(1150, 278, o, "Two Hadoop Streaming jobs: statistics, then normalization")


# ------------------------------------------------------------------ example photo
def data_uri(im: Image.Image, fmt="PNG") -> str:
    buf = io.BytesIO()
    im.save(buf, fmt, **({"quality": 92} if fmt == "JPEG" else {}))
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"


def example() -> dict:
    lookup = lambda name: next(l.split()[1:] for l in open(RAW / name) if l.split()[0] == EXAMPLE)  # noqa: E731, E741
    im = Image.open(RAW / "images" / lookup("images.txt")[0]).convert("RGB")
    x, y, w, h = (float(v) for v in lookup("bounding_boxes.txt"))
    boxed = im.copy()
    ImageDraw.Draw(boxed).rectangle([x, y, x + w, y + h], outline="#f47230", width=4)
    crop = im.crop((int(x), int(y), int(x + w), int(y + h)))
    small = crop.resize((224, 224), Image.BILINEAR)
    mean, std = np.array([0.471774, 0.470920, 0.405665]), np.array([0.235584, 0.231691, 0.258334])
    z = (np.asarray(small) / 255 - mean) / std
    planes = [Image.fromarray(np.uint8(np.clip((z[..., c] + 2.2) / 4.8, 0, 1) * 255)) for c in range(3)]
    return {"photo": data_uri(im, "JPEG"), "boxed": data_uri(boxed, "JPEG"), "crop": data_uri(crop, "JPEG"),
            "small": data_uri(small), "planes": [data_uri(p) for p in planes],
            "photo_size": im.size, "crop_size": crop.size}


# ------------------------------------------------------------------ slides
CSS = """
@page { size: 1280px 720px; margin: 0 }
* { box-sizing: border-box; margin: 0; padding: 0 }
body { font-family: "Adwaita Sans", Inter, "Liberation Sans", Arial, sans-serif; color: #14202e; -webkit-print-color-adjust: exact }
svg text { font-family: inherit }
.slide { width: 1280px; height: 720px; padding: 52px 64px 60px; position: relative; overflow: hidden; break-after: page; background: #fff }
.slide:last-child { break-after: auto }
h1 { font-size: 38px; line-height: 1.2; font-weight: 700; letter-spacing: -0.018em; max-width: 1152px }
.lead { font-size: 21px; line-height: 1.45; color: #53606e; margin-top: 10px; max-width: 1060px }
.foot { position: absolute; left: 64px; right: 64px; bottom: 24px; font-size: 14px; color: #53606e; display: flex; justify-content: space-between }
.cols { display: flex; gap: 48px; margin-top: 30px; align-items: flex-start }
.side { flex: 1 }
.side p, .body p { font-size: 23px; line-height: 1.42; margin-bottom: 22px }
.side b, .body b { font-weight: 650 }
.big { font-size: 60px; font-weight: 700; letter-spacing: -0.03em; line-height: 1 }
.cap { font-size: 19px; line-height: 1.4; color: #53606e; margin-top: 8px }
table { border-collapse: collapse; width: 100%; font-size: 22px }
th { text-align: left; font-weight: 500; color: #53606e; font-size: 19px; padding: 8px 14px 8px 0; border-bottom: 1.5px solid #aab3bd }
td { padding: 13px 14px 13px 0; border-bottom: 1px solid #e3e7ec }
td:first-child { font-weight: 650 }
.n { text-align: right; font-variant-numeric: tabular-nums }
code, pre { font-family: "Geist Mono", "Liberation Mono", monospace }
code { font-size: 0.92em }
.title { background: #0f1e33; color: #fff; padding: 0 }
.title .t { position: absolute; left: 64px; top: 170px; width: 600px }
.title h1 { font-size: 50px; line-height: 1.12 }
.title p { font-size: 22px; line-height: 1.5; color: #c5d3e4; margin-top: 26px }
.title img { position: absolute; right: 0; top: 0; height: 720px; width: 540px; object-fit: cover }
.title .who { position: absolute; left: 64px; bottom: 56px; font-size: 18px; line-height: 1.6; color: #c5d3e4 }
"""


def build() -> str:
    ex = example()
    p = (1, 2, 4, 8)
    ts_c = median("phase1_strong.csv", compute, version="seq", dataset="full")
    ts_t = median("phase1_strong.csv", total, version="seq", dataset="full")
    omp = lambda fn, n, s="full": median("phase1_strong.csv", fn, version="omp", dataset=s, threads_per_worker=n)  # noqa: E731
    thr = lambda n: median("phase1_strong.csv", compute, version="threads", dataset="full", threads_per_worker=n)  # noqa: E731
    mpi = lambda n, s="full", where="host": median(f"phase2/strong_{where}.csv", total, dataset=s, workers=n)  # noqa: E731
    job = lambda j, s: median("phase3/jobs.csv", lambda r: float(r["elapsed_s"]), experiment="compare", job=j, set=s)  # noqa: E731

    omp8 = f"{round(omp(compute, 8), 3) + 1e-9:.2f} s"  # 1.355 -> 1.36, as in the report
    omp_c = [ts_c / omp(compute, n) for n in p]
    omp_t = [ts_t / omp(total, n) for n in p]
    mpi_t = [ts_t / mpi(n) for n in p]
    clu_t = ts_t / mpi(8, where="cluster")
    serial = [median("phase1_strong.csv", total, version="seq", dataset=s) for s in SETS]
    hadoop = [job("stats", s) + job("normalize", s) for s in SETS]
    cuda = {k: sum(float(r[k]) for r in rows("bonus/cuda_breakdown_full.csv"))
            for k in ("stage_s", "upload_s", "kernel_s", "download_s", "host_s")}
    cuda_sum = sum(cuda.values())
    print(f"omp {omp_c[-1]:.2f}/{omp_t[-1]:.2f} threads {ts_c / thr(8):.2f} mpi {mpi_t[-1]:.2f} cluster {clu_t:.2f} "
          f"hadoop/serial {[round(h / s) for h, s in zip(hadoop, serial)]} cuda {cuda_sum:.2f}")

    out: list[str] = []

    def slide(title, body, section="", lead="") -> None:
        n = len(out) + 2
        out.append(f'<section class="slide"><h1>{title}</h1>' + (f'<p class="lead">{lead}</p>' if lead else "") + body +
                   f'<div class="foot"><span>{section}</span><span>{n}</span></div></section>')

    pw, ph = ex["photo_size"]
    cw, ch = ex["crop_size"]
    planes = "".join(f'<img src="{s}" style="position:absolute;left:{i * 26}px;top:{i * 26}px;width:172px;border:2px solid #fff">'
                     for i, s in enumerate(ex["planes"]))
    slide("Every bird photo becomes a normalized 224 × 224 tensor", f"""
<div style="display:grid;grid-template-columns:370px 260px 200px 226px;column-gap:32px;align-items:center;margin-top:34px;height:250px">
 <img src="{ex['boxed']}" style="width:370px"><img src="{ex['crop']}" style="width:260px">
 <img src="{ex['small']}" style="width:200px"><div style="position:relative;height:226px">{planes}</div></div>
<div style="display:grid;grid-template-columns:370px 260px 200px 226px;column-gap:32px;margin-top:12px" class="cap">
 <div>Photo, {pw} × {ph}, with its bounding box</div><div>Crop, {cw} × {ch}</div><div>Resize, 224 × 224</div><div>Normalize: three float32 channels</div></div>
<div class="cols body" style="margin-top:36px">
 <p style="flex:1"><b>Pass 1</b> finds the mean and standard deviation of each colour channel over the 5,993 training images. This is one global reduction.</p>
 <p style="flex:1"><b>Pass 2</b> normalizes all 11,787 images with that result. It cannot start until pass 1 has finished everywhere.</p></div>""",
          "The computation. Photo: CUB-200-2011")

    slide("Decoding first turns 1.07 GiB of JPEG into 5.90 GiB of pixels", """
<div class="cols" style="margin-top:44px"><div style="flex:1.05"><table>
<tr><th>CUB-200-2011</th><th class="n">Before</th><th class="n">After</th></tr>
<tr><td>Images</td><td class="n">11,788</td><td class="n">11,787</td></tr>
<tr><td>Size</td><td class="n">1.07 GiB</td><td class="n">5.90 GiB</td></tr>
<tr><td>Format</td><td class="n">JPEG</td><td class="n">raw RGB shards</td></tr>
<tr><td>Species</td><td class="n">200</td><td class="n">200</td></tr>
<tr><td>Train / test</td><td class="n"></td><td class="n">5,993 / 5,794</td></tr></table></div>
<div class="side"><p><b>Cleaning.</b> One duplicate image dropped, 8 grayscale images converted to RGB, 30 bounding boxes clamped to the image.</p>
<p><b>Why decode once.</b> The C++ programs then measure our computation, not a JPEG library.</p>
<p><b>Input sizes.</b> Class-balanced subsets of 100 MB and 500 MB, plus the full set. Hadoop gets the same pixels as base64 text, 1.33 times larger.</p></div></div>""",
          "Dataset and preprocessing")

    slide("Six implementations, one answer, checked bit for bit", """
<div style="margin-top:26px"><table>
<tr><th>Version</th><th>Model</th><th>How pass 1 is merged</th><th>Barrier between the passes</th></tr>
<tr><td>Sequential C++</td><td>baseline</td><td>none</td><td>none</td></tr>
<tr><td>OpenMP</td><td>shared memory</td><td>user-defined reduction</td><td>end of the parallel region</td></tr>
<tr><td>C++ threads</td><td>shared memory</td><td>per-worker sums</td><td>join</td></tr>
<tr><td>MPI</td><td>distributed memory</td><td>MPI_Allreduce</td><td>the Allreduce itself</td></tr>
<tr><td>Hadoop Streaming</td><td>MapReduce</td><td>combiner and reducer</td><td>end of job 1</td></tr>
<tr><td>CUDA (bonus)</td><td>GPU</td><td>sums per image, added on the host</td><td>host</td></tr></table></div>
<div class="body" style="margin-top:24px"><p>Resize and sums use integers only, so adding partial results gives the same answer in any order. Every version must reproduce the reference sums and two checksums for each of the 11,787 images.</p></div>""",
          "Correctness")

    slide(f"OpenMP reaches {omp_c[-1]:.2f}× on 8 cores", f"""
<div class="cols">{scaling_chart([("OpenMP", OMP, omp_c, 0)], "threads")}
<div class="side" style="padding-top:12px"><p><b>{ts_c:.2f} s</b> of sequential compute falls to <b>{omp8}</b>, an efficiency of {omp_c[-1] / 8:.2f}.</p>
<p>A parallel loop over images with one reduction. No locks and no atomics in the loop.</p>
<p>Our own thread pipeline with bounded queues gets {ts_c / thr(8):.2f}×.</p>
<p>With 700 MiB per thread, the scaled speedup is 7.02 at 8 threads.</p></div></div>""", "Phase 1: shared memory")

    slide("The missing 10% is clock speed, not serial code", f"""
<div class="cols" style="margin-top:36px;gap:64px"><div style="flex:1"><table>
<tr><th>perf stat, full set</th><th class="n">1 thread</th><th class="n">8 threads</th></tr>
<tr><td>Instructions</td><td class="n">91.3 billion</td><td class="n">91.3 billion</td></tr>
<tr><td>Effective clock</td><td class="n">3.93 GHz</td><td class="n">3.55 GHz</td></tr></table>
<p class="cap" style="font-size:23px;margin-top:22px;color:#14202e">3.55 / 3.93 = 0.90, the same as the measured efficiency. The laptop slows its clock when all cores are busy.</p></div>
<div style="flex:1"><p style="font-size:22px;font-weight:650;margin-bottom:14px">False sharing: slowdown against local counters</p>
{hbars([("Packed", 17.9, OMP), ("Padded", 1.2, OMP), ("Local", 1.0, OMP)], 540, lambda v: f"{v:.1f}×", label_w=90)}
<p class="cap">8 threads, one counter update per pixel</p></div></div>
<div class="body" style="margin-top:38px"><p><b>Scheduling made no difference.</b> We expected dynamic to win because crop areas vary 24 times. But the cost depends on the fixed 224 × 224 output, so work per image is nearly constant and all schedules land within 4%.</p></div>""",
          "Phase 1: profiling")

    slide("MPI ranks exchange 0.4 MiB to process 5.9 GiB",
          f'<div style="margin-top:28px">{mpi_diagram()}</div>'
          '<div class="body" style="margin-top:22px"><p>Pixels never travel: each rank reads its own part of the data. Communication is under 0.1% of the run time.</p></div>',
          "Phase 2: distributed memory")

    slide("End to end, MPI beats OpenMP", f"""
<div class="cols">{scaling_chart([("MPI", MPI, mpi_t, 0), ("OpenMP", OMP, omp_t, 0)])}
<div class="side" style="padding-top:12px"><p><b>Compute time is a tie</b>: 7.17× for MPI and {omp_c[-1]:.2f}× for OpenMP.</p>
<p><b>Start-up is not.</b> OpenMP opens the whole set serially, about 0.25 s. Each MPI rank opens only its own share, 0.04 s.</p>
<p><b>Across 4 containers over TCP</b> we still get {clu_t:.2f}×, because the program barely communicates.</p>
<p>Small messages take 0.5 µs round trip in shared memory and 12.5 µs between containers.</p></div></div>""",
          "Phase 2: total run time including start-up and output, full set")

    slide("On Hadoop, the same two passes become two jobs", f"""
<div style="margin-top:40px">{hadoop_diagram()}</div>
<div class="cols body" style="margin-top:36px">
<p style="flex:1"><b>Cluster.</b> Docker containers: 1 NameNode, 1 ResourceManager, 3 DataNodes and 3 NodeManagers.</p>
<p style="flex:1"><b>Replication.</b> Going from 2 copies to 3, 1 and back took about 12 s each. The number of blocks never changed.</p>
<p style="flex:1"><b>Result.</b> Identical to the serial, OpenMP and MPI output on all three sets.</p></div>""", "Phase 3: MapReduce")

    slide("Hadoop is 16 to 171 times slower than serial here", f"""
<div class="cols">{compare_chart([("Hadoop", HADOOP, hadoop, 0), ("Serial", SERIAL, serial, 0),
                                  ("OpenMP", OMP, [omp(total, 8, s) for s in SETS], -9), ("MPI", MPI, [mpi(8, s) for s in SETS], 11)])}
<div class="side" style="padding-top:12px"><p><b>About 27 s is fixed cost</b>: starting JVMs and containers for two jobs. The 100 MB set needs only {serial[0]:.2f} s of work.</p>
<p><b>Each extra MiB also costs more</b>: 21.8&nbsp;ms against 1.66&nbsp;ms for serial, spent on base64, pipes and reading the input twice.</p>
<p><b>So more data never closes the gap on this cluster.</b> Hadoop pays off when data outgrows one machine, or when a machine is likely to fail during a job.</p></div></div>""",
          "Phase 3: end-to-end time; 8 threads, 8 ranks; HDFS upload not included")

    slide("The combiner cuts shuffle traffic 31 times, but not the run time", f"""
<div class="cols" style="margin-top:46px;gap:60px"><div>
<p style="font-size:22px;font-weight:650;margin-bottom:14px">Shuffle traffic, job 1, full set</p>
{hbars([("No combiner", 1215993 / 1024, SERIAL), ("Combiner", 38810 / 1024, HADOOP)], 660, lambda v: f"{v:,.0f} KiB", label_w=130)}
<table style="margin-top:34px"><tr><th></th><th class="n">No combiner</th><th class="n">Combiner</th></tr>
<tr><td>Records reaching the reducer</td><td class="n">35,958</td><td class="n">966</td></tr>
<tr><td>Job time</td><td class="n">79.2 s</td><td class="n">81.0 s</td></tr></table></div>
<div class="side"><p><b>Why it is safe.</b> Integer addition gives the same sum in any grouping, so one program is both combiner and reducer.</p>
<p><b>Why it is not faster.</b> Our shuffle was about 1 MiB to begin with. The time goes into the map work, and the combiner adds one more process per map task.</p>
<p><b>When it helps.</b> When map output is large compared with the map computation.</p></div></div>""", "Phase 3: combiner experiment")

    slide("We stopped a worker mid-job and still got the exact result", f"""
<div style="margin-top:24px">{failure_chart()}</div>
<div class="cols body" style="margin-top:16px"><p style="flex:1"><b>Cost.</b> 187 s instead of 81 s, with 69 map attempts instead of 63.</p>
<p style="flex:1"><b>Partial failure.</b> A dead node looks just like a slow one until its heartbeat times out.</p>
<p style="flex:1"><b>Repair.</b> HDFS re-created all 39 missing copies on its own.</p></div>""",
          "Phase 3: failure experiment, job 1 on the full set; timeouts shortened from 10 min to 20–30 s")

    slide(f"Bonus: GPU kernels take {cuda['kernel_s']:.2f} s of a {cuda_sum:.1f} s run", f"""
<div class="cols" style="margin-top:40px;gap:60px"><div>
<p style="font-size:22px;font-weight:650;margin-bottom:14px">Where the CUDA run spends its time, full set</p>
{hbars([("Copy to staging buffer", cuda["stage_s"], SERIAL), ("Upload", cuda["upload_s"], SERIAL), ("GPU kernels", cuda["kernel_s"], OMP),
        ("Download", cuda["download_s"], SERIAL), ("Checksums on the CPU", cuda["host_s"], SERIAL)], 640, lambda v: f"{v:.2f} s", label_w=220)}
<p class="cap" style="margin-top:14px">{ts_c / cuda_sum:.1f}× over serial, but slower than OpenMP on 8 cores ({omp8})</p></div>
<div class="side"><p><b>Hybrid MPI and OpenMP.</b> 1&nbsp;×&nbsp;8, 2&nbsp;×&nbsp;4, 4&nbsp;×&nbsp;2 and 8&nbsp;×&nbsp;1 all take the same compute time within 2%.</p>
<p><b>RPC query service.</b> A TCP server answers questions about the MapReduce results. With a 500 ms timeout, a slow server and a hung one look identical to the client.</p>
<p><b>Second MapReduce job.</b> Normalization, plus statistics for each of the 200 species.</p></div></div>""", "Bonus work")

    cmd = lambda c: f'<pre style="font-size:20px;line-height:1.45;padding:6px 0">{c}</pre>'  # noqa: E731
    slide("Demo", f"""
<div class="body" style="margin-top:26px">
<p style="margin-bottom:4px"><b>The MapReduce programs without Hadoop</b>, through a plain pipe, checked against the reference</p>{cmd("scripts/hadoop/local_test.sh 100MB")}
<p style="margin:22px 0 4px"><b>The same programs on the cluster</b>, about 30 s for 100 MB</p>{cmd("scripts/hadoop/cluster.sh up<br>scripts/hadoop/job.sh put 100MB<br>scripts/hadoop/job.sh all 100MB")}
<p style="margin:22px 0 4px"><b>Where HDFS put the blocks</b></p>{cmd("scripts/hadoop/cluster.sh exec hdfs fsck /cub/100MB.txt -files -blocks -locations")}
<p style="margin:22px 0 4px"><b>A slow server against a hung one</b> (needs the full Hadoop results)</p>{cmd("scripts/rpc_demo.sh")}</div>""", "Run from the repository root")

    slide("What we learned", """
<div class="cols" style="margin-top:40px;gap:72px"><div class="side">
<p style="font-size:24px;font-weight:650">Limits of MapReduce we hit</p>
<p><b>High fixed latency.</b> About 13 s per job before the first record.</p>
<p><b>No state between jobs.</b> The second pass reads and decodes the whole input again.</p>
<p><b>Text records.</b> Binary images become base64: 33% more bytes and 13 times the CPU time of the serial program.</p>
<p><b>Map output has one copy.</b> Losing a node means redoing maps that had finished.</p></div>
<div class="side"><p style="font-size:24px;font-weight:650">Lessons</p>
<p><b>Make the result exact.</b> Then every version and every failure test has a yes-or-no check.</p>
<p><b>Measure before explaining.</b> We were wrong about dynamic scheduling and about the GPU.</p>
<p><b>Move the computation to the data.</b> Funnelling data through one place was always the bottleneck.</p>
<p><b>Each model buys something else.</b> OpenMP: least code. MPI: best time. Hadoop: surviving a lost machine.</p></div></div>""",
          "All nodes were containers on one laptop (Ryzen 7 5800H, 8 cores, 14 GiB RAM)")

    title = f"""<section class="slide title"><img src="{ex['photo']}" alt="Blue Jay">
<div class="t"><h1>Normalizing 11,787 bird photos, six ways</h1>
<p>One image pipeline in sequential C++, OpenMP, C++ threads, MPI, Hadoop and CUDA</p></div>
<div class="who">SW 401 Parallel and Distributed Systems, final presentation<br>Ali Ashraf Hassan Abdelghany, Ahmad Muhammadi,<br>Omar Ali, Abdullah Ayman</div></section>"""
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Normalizing 11,787 bird photos, six ways</title>'
            f"<style>{CSS}</style></head><body>{title}{''.join(out)}</body></html>")


def main() -> None:
    browser = next((b for b in map(shutil.which, ("chromium", "google-chrome-stable", "google-chrome")) if b), None)
    if not browser:
        sys.exit("chromium (or google-chrome) is needed to print the slides to PDF")
    html, pdf = REPO / "build" / "presentation.html", REPO / "presentation.pdf"
    html.parent.mkdir(exist_ok=True)
    html.write_text(build(), encoding="utf-8")
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", html.as_uri()],
                   check=True, timeout=60, stderr=subprocess.DEVNULL)
    print(f"wrote {pdf.relative_to(REPO)}")


if __name__ == "__main__":
    main()
