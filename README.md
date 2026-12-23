# CUB-200-2011 Predecoding & Normalization Pipeline

SW401 (Parallel and Distributed Systems) course project. It turns the CUB-200-2011
bird images into bounding-box-cropped, 224×224, per-channel-normalized tensors, and
implements that same computation as sequential C++, OpenMP, C++ threads, MPI,
Hadoop Streaming and CUDA. Every implementation must match one frozen reference **bit for bit**.

- Reports: [report.pdf](report.pdf) (Phase 1), [report_phase2.pdf](report_phase2.pdf), [report_final.pdf](report_final.pdf)
- Slides: [presentation.pdf](presentation.pdf), rebuilt with `make presentation` (needs Chromium)
- Measured results: `results/timings/phase1_summary.md`, `results/timings/phase2/summary.md`, `results/timings/phase3/summary.md`
- Full plan and design: [docs/PLAN.md](docs/PLAN.md)
- Dataset and binary format: [data/README.md](data/README.md), [preprocessing/cubfmt.py](preprocessing/cubfmt.py)
- Exact spec of the core computation: [preprocessing/reference.py](preprocessing/reference.py)

| Part                                                                        | Status |
| --------------------------------------------------------------------------- | ------ |
| Preprocessing (validate, predecode, subsets, reference)                     | Done   |
| Sequential baseline, OpenMP, C++ thread pipeline, correctness checker       | Done   |
| Phase 1 benchmarks, plots, memory-hierarchy experiments                     | Done   |
| Phase 1 report (`report.pdf`)                                               | Done   |
| Phase 1 video (linked in `report.pdf`)                                      | Done   |
| Phase 2: MPI, Docker cluster, benchmarks, report (`report_phase2.pdf`)      | Done   |
| Phase 2 video (linked in `report_phase2.pdf`)                               | Done   |
| Phase 3: Hadoop Streaming jobs, Docker Hadoop cluster, experiments          | Done   |
| Bonuses: hybrid MPI + OpenMP, CUDA, RPC query service, second MapReduce job | Done   |
| Final report (`report_final.pdf`)                                           | Done   |
| Final presentation slides (`presentation.pdf`)                              | Done   |

---

## First-time setup and run order

Run every command **from the repository root**.

### 0. Prerequisites

| Tool                                    | Needed for                                | Install (Arch / Ubuntu)                                        |
| --------------------------------------- | ----------------------------------------- | -------------------------------------------------------------- |
| git, make, g++ ≥ 11 with OpenMP         | everything                                | `pacman -S base-devel` / `apt install build-essential`         |
| conda (Miniconda or Anaconda)           | Python preprocessing                      | <https://docs.conda.io/en/latest/miniconda.html>               |
| perf                                    | Phase 1 cache experiment                  | `pacman -S perf` / `apt install linux-tools-$(uname -r)`       |
| OpenMPI                                 | Phase 2                                   | `pacman -S openmpi` / `apt install openmpi-bin libopenmpi-dev` |
| Docker (with the compose plugin)        | Phase 2 cluster, Phase 3 (Hadoop cluster) | distro package                                                 |
| CUDA toolkit (`nvcc`) and an NVIDIA GPU | bonus: CUDA version                       | `pacman -S cuda` / NVIDIA's packages                           |
| latexmk + TeX Live                      | rebuilding the reports                    | `pacman -S texlive` / `apt install texlive-full latexmk`       |

Disk: about **55 GB** free (1.1 GB download, 1.2 GB extracted, 5.9 GB predecoded full set,
0.6 GB subsets, 10.5 GB weak-scaling subsets, 8.9 GB Hadoop text sets, 16 GB for HDFS replicas inside Docker, plus outputs). RAM: 8 GB or more.

### 1. Clone and create the Python environment

```bash
git clone git@github.com:AliAshraf69420/Parallel-Distributed-Project.git
cd Parallel-Distributed-Project
conda env create -f environment.yml      # once; later: conda env update -f environment.yml --prune
conda activate sw401                     # every new terminal
```

Use this environment: it pins Pillow and libjpeg-turbo, so everyone decodes the JPEGs to
identical pixels.

### 2. Download the dataset

Download `CUB_200_2011.tgz` (≈ 1.1 GB) from the official CUB-200-2011 page on Caltech Data
and extract it into `data/raw/`:

```bash
cd data/raw && tar -xzf /path/to/CUB_200_2011.tgz && cd ../..
# result: data/raw/CUB_200_2011/{images/, images.txt, bounding_boxes.txt, ...}
```

### 3. Preprocess (in this order)

Each step reads the previous step's output. Or run all of them with `make data`.

| #   | Command                                                                                                | Produces                                                                                                              | Time\* |
| --- | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------- | ------ |
| 1   | `python preprocessing/validate.py`                                                                     | `data/processed/manifest.csv`, `results/preprocessing/{validation.json, dropped.csv}`                                 | ~5 s   |
| 2   | `python preprocessing/predecode.py`                                                                    | `data/processed/full/` (index + 6 shards, 5.9 GiB, verified)                                                          | ~25 s  |
| 3   | `python preprocessing/make_subsets.py`                                                                 | `data/processed/{100MB,500MB}/`                                                                                       | ~5 s   |
| 4   | `python preprocessing/reference.py`                                                                    | `results/reference/{full,100MB,500MB}/{stats.json, checksums.csv}`                                                    | ~100 s |
| 5   | `python preprocessing/make_subsets.py --sizes 700 1400 2800 5600 --reports results/preprocessing/weak` | weak-scaling sets `data/processed/{700,1400,2800,5600}MB/` (p × 700 MiB)                                              | ~20 s  |
| 6   | `python preprocessing/reference.py --sets 700MB 1400MB 2800MB 5600MB`                                  | their references                                                                                                      | ~150 s |
| 7   | `python preprocessing/to_text.py`                                                                      | Hadoop text sets `data/processed/text/{100MB,500MB,full}.txt` (one image per line, base64 pixels; 8.1 GiB for `full`) | ~45 s  |

\* Ryzen 7 5800H (8 cores / 16 threads), NVMe SSD.

**Expected results.** If any of these differ, stop and ask before going further:

- `validate.py` drops **exactly 1 image**: id 3340, a byte-identical duplicate of id 3310.
  It converts 8 grayscale images to RGB and clamps 30 bounding boxes.
- After preprocessing: **11,787 images** (5,993 train / 5,794 test), 200 classes.
- `reference.py` prints `full: ... mean=[0.471774, 0.470920, 0.405665] std=[0.235584, 0.231691, 0.258334]`.
- Once `results/reference/` is committed, `git status results/reference/` should show no
  changes to any `checksums.csv`. That proves your preprocessing matches everyone else's.
  (`stats.json` also stores run times, so only that file may differ.)

### 4. Build the C++ implementations

```bash
make            # -> build/{seq,omp,threads,memexp}, build/hadoop/*, build/hadoop_finalize, build/rpc_*,
                #    plus build/{mpi,pingpong} if mpicxx is installed and build/cuda if nvcc is installed
                # (flags: -O3 -march=native -ffp-contract=off)
```

### 5. Run and verify

```bash
make test       # runs seq, omp, threads, mpi (4 ranks), cuda and the MapReduce programs (through
                # a local pipe, no Hadoop needed) on the 100MB set, checking each against the reference
```

Each run of `build/<version>` writes `stats.json` and `checksums.csv` to
`results/runs/<version>/<set>/` (gitignored). `tests/check.py` compares them with
`results/reference/<set>/` and prints `PASS` or `FAIL`:

```bash
build/seq --set full --preload
python tests/check.py --set full --run results/runs/seq/full

build/omp --set full -t 8 --schedule dynamic,8 --preload --csv results/timings/omp.csv
python tests/check.py --set full --run results/runs/omp/full      # or: make check V=omp SET=full
```

Options common to every implementation (`build/seq --help`):

| Option                | Meaning                                                                                       |
| --------------------- | --------------------------------------------------------------------------------------------- |
| `--set SET`           | `full`, `500MB`, `100MB` (or a path to a set directory)                                       |
| `-t N`                | threads (parallel versions)                                                                   |
| `--schedule S`        | OpenMP schedule: `static[,k]`, `dynamic[,k]`, `guided[,k]`                                    |
| `--order O`           | processing order: `id` (storage order), `area-desc`, `area-asc` (by crop area)                |
| `--preload`           | read the set into the page cache before timing, so the times measure compute rather than disk |
| `--cache`             | resize every image once in pass 1 and reuse it in pass 2 (~1.8 GB RAM for `full`)             |
| `--csv FILE`          | append one timing row (load, pass1, merge, pass2, write, total)                               |
| `--write FILE`        | also write all normalized tensors (n × 602,112 bytes; ≈ 7.1 GB for `full`)                    |
| `--record-times FILE` | `seq` only: per-image pass-2 time and crop size                                               |

Reference timings on the full set with `--preload`: `seq` ≈ 12.3 s, and `omp -t 8` / `threads -t 8` ≈ 1.6 s.

### 6. Phase 1 benchmarks and plots

**One command for all of Phase 1** (steps 5 to 7 below, then the report; about 15 min):

```bash
scripts/run_phase1.sh                  # build, test, bench, memexp, perf, plots, report
scripts/run_phase1.sh plots report     # only some steps
scripts/run_phase1.sh --help           # list of steps
```

It overwrites the committed timings in `results/timings/`, which the report quotes, so
reread the report afterwards if the numbers moved. The individual commands follow.

Close other programs first (the runner warns if the load average is high).

```bash
python scripts/bench/phase1.py       # ~10 min: strong, schedule, weak, per-image times
python plots/phase1.py               # -> plots/phase1/*.png, results/timings/phase1_summary.md
make report                          # -> report.pdf, report_phase2.pdf, report_final.pdf (LaTeX in report/)
```

Every configuration gets one warm-up run plus 3 measured runs (the median is reported), uses
`--preload`, and pins threads one per physical core (`OMP_PROC_BIND=close OMP_PLACES=cores`).
The first measured run of each configuration is checked bit-exactly; a FAIL aborts the run.
Raw rows go to `results/timings/phase1_*.csv`, and machine details to `phase1_env.json`.

### 7. Memory-hierarchy experiments

```bash
build/memexp wss                     # load latency vs working-set size, pointer chase (L1/L2/L3/DRAM)
build/memexp stride                  # time per access vs stride
build/memexp resize-order            # row-major vs column-major resize (identical output)
build/memexp false-sharing -t 8      # packed vs padded vs local per-thread counters
perf stat -e cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses \
    build/memexp resize-order --variant col    # repeat with --variant row
```

The report's numbers were produced with each command's output redirected to
`results/timings/memexp/<name>.csv` (and `perf stat -x, -o results/timings/memexp/perf_<name>.csv`);
`python plots/phase1.py` turns them into `plots/phase1/{latency,stride}.png` and tables.

### 8. Phase 2: MPI

On one machine (shared-memory transport):

```bash
mpirun -n 8 --bind-to core build/mpi --set full --preload
python tests/check.py --set full --run results/runs/mpi/full
mpirun -n 2 --map-by slot:PE=4 --bind-to core build/mpi --set full --preload -t 4   # hybrid: 2 ranks x 4 threads
mpirun -n 2 --bind-to core build/pingpong > pingpong.csv                              # latency vs bandwidth
```

MPI-only options of `build/mpi`:

| Option                            | Meaning                                                                                           |
| --------------------------------- | ------------------------------------------------------------------------------------------------- |
| `--partition work\|count\|pixels` | what rank 0 balances when it cuts the records into blocks (default `work`)                        |
| `--collect send\|isend`           | overlap experiment: ranks 1..P-1 ship every tensor to rank 0, blocking or overlapped with compute |
| `-t N`                            | OpenMP threads inside each rank (hybrid)                                                          |

Each run also writes `ranks.csv` (per-rank records, bytes and times) next to `stats.json`.

On the 4-node Docker cluster (4 containers x 2 physical cores, TCP between nodes):

```bash
scripts/mpi/cluster.sh up                                    # build image, start nodes, compile into build-cluster/
scripts/mpi/cluster.sh spread -n 8 build-cluster/mpi --set full --preload --out results/runs/cluster/full
python tests/check.py --set full --run results/runs/cluster/full
scripts/mpi/cluster.sh spread -n 2 build-cluster/pingpong    # across two nodes
scripts/mpi/cluster.sh down
```

`run` fills node1 first, then node2, and so on; `spread` places ranks round-robin over the
nodes. The hostfile is `scripts/mpi/hostfile`. The `cpuset` values in
`scripts/mpi/docker-compose.yml` pin each node to two physical cores of a Ryzen 7 5800H;
change them for a different CPU.

All Phase 2 measurements and plots (about 15 minutes, cluster must be up):

```bash
python scripts/bench/phase2.py       # -> results/timings/phase2/   (--no-cluster for host only)
python plots/phase2.py               # -> plots/phase2/*.png, results/timings/phase2/summary.md
```

### 9. Phase 3: Hadoop Streaming

The MapReduce programs can be tested without Hadoop, exactly as Streaming runs them:

```bash
scripts/hadoop/local_test.sh 100MB     # cat data | mapper | sort | reducer, then checks the result
```

| Program                         | Role                                                                                                        |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `build/hadoop/mapper_stats`     | Job 1 mapper: resize each train image, emit its exact sums under `all:<channel>` and `cls<class>:<channel>` |
| `build/hadoop/reducer_stats`    | Job 1 reducer and combiner: add the values of each key                                                      |
| `build/hadoop/mapper_normalize` | Job 2 (map-only): normalize every image with Job 1's result, emit its two CRCs                              |
| `build/hadoop_finalize`         | turn both jobs' outputs into `stats.json`, `checksums.csv`, `per_class.csv` for `tests/check.py`            |

On the Docker Hadoop cluster (Hadoop 3.4.1: 1 NameNode, 1 ResourceManager, 3 DataNodes, 3 NodeManagers;
needs about 6 GB of free RAM):

```bash
scripts/hadoop/cluster.sh up            # start; waits until HDFS and YARN are ready
scripts/hadoop/job.sh put 100MB         # upload data/processed/text/100MB.txt to HDFS (/cub/)
scripts/hadoop/job.sh all 100MB         # Job 1 + Job 2 + bit-exact check against the reference
scripts/hadoop/job.sh stats full --no-combiner     # one job with options (see the script header)
scripts/hadoop/cluster.sh exec hdfs fsck /cub/100MB.txt -files -blocks -locations
scripts/hadoop/cluster.sh exec hdfs dfs -setrep -w 3 /cub/100MB.txt
scripts/hadoop/cluster.sh stop nm3      # failure experiment by hand: stop a NodeManager ...
scripts/hadoop/cluster.sh stop dn3      # ... and a DataNode while a job runs
scripts/hadoop/cluster.sh status        # live/dead DataNodes, RUNNING/LOST NodeManagers
scripts/hadoop/cluster.sh down          # stop everything and delete the HDFS data
```

Web UIs while the cluster is up: NameNode <http://localhost:9870>, ResourceManager
<http://localhost:8088>. The cluster configuration is `scripts/hadoop/config`; its failure
timeouts are shortened from Hadoop's 10-minute defaults to 20-30 s so a failure is detected
quickly. Each job's full client log, with all counters, is kept in
`results/timings/phase3/logs/`.

All Phase 3 experiments (about 25 minutes; upload, fsck, replication change, comparison runs,
combiner, failure) and their tables and plots:

```bash
python scripts/bench/phase3.py       # -> results/timings/phase3/ (jobs.csv, hdfs.json, failure.json, fsck_*.txt)
python plots/phase3.py               # -> plots/phase3/*.png, results/timings/phase3/summary.md
```

### 10. Bonuses

```bash
# CUDA version (needs nvcc and an NVIDIA GPU); prints where the time goes (stage/upload/kernel/download/host)
build/cuda --set full -t 8 --preload
python tests/check.py --set full --run results/runs/cuda/full

# RPC query service in front of the MapReduce results (run `scripts/hadoop/job.sh all full` first)
build/rpc_server --set full &                 # serves results/runs/hadoop/full on 127.0.0.1:4010
build/rpc_client STATS
build/rpc_client CLASS 0
build/rpc_client --timeout-ms 500 --retries 1 IMAGE 1
scripts/rpc_demo.sh                           # healthy, slow, hung and killed server side by side

# Hybrid MPI + OpenMP: see section 8 (-t N). Second MapReduce job: Job 2 in section 9.
```

The saved output of the RPC demo is `results/bonus/rpc_demo.txt`; the CUDA timings are in
`results/timings/bonus/`.

---

## Repository layout

```
├── environment.yml       conda env `sw401` (Python side)
├── Makefile              build / data / test / check
├── docs/PLAN.md          project plan (all phases)
├── preprocessing/        Python: validate → predecode → subsets → reference → Hadoop text
├── src/common/           shared C++: set reader, kernels (resize/stats/normalize/CRC), driver
├── src/seq/, src/omp/    one main.cpp each: only the loops differ
├── src/threads/          std::thread pipeline: reader -> workers -> writer, bounded queues
├── src/memexp/           memory-hierarchy and false-sharing experiments
├── src/mpi/              MPI version (main.cpp) and ping-pong benchmark
├── src/hadoop/           Hadoop Streaming mapper/combiner/reducer, normalize mapper, finalize tool
├── src/cuda/             GPU version (bonus)
├── src/rpc/              TCP query service and client (bonus)
├── scripts/run_phase1.sh all of Phase 1 in one command
├── scripts/rpc_demo.sh   RPC timeout/failure demo (bonus)
├── scripts/mpi/          Docker MPI cluster: Dockerfile, compose file, hostfile, cluster.sh
├── scripts/hadoop/       Docker Hadoop cluster: compose file, config, cluster.sh, job.sh, local_test.sh
├── scripts/bench/        benchmark runners (phase1.py, phase2.py, phase3.py)
├── plots/                plot + table scripts and their PNG output
├── presentation/         slide source: build.py writes HTML and prints presentation.pdf
├── tests/check.py        bit-exact comparison against results/reference/
├── data/                 raw/ and processed/ are gitignored; README has download steps
└── results/              preprocessing reports, reference outputs, timings (runs/ gitignored)
```

## Troubleshooting

- **`no set at 'full'`**: run from the repo root, or pass `--set data/processed/full`.
- **`ModuleNotFoundError: numpy`**: the conda env is not active (`conda activate sw401`).
- **Times are much slower the first time**: the set was not in the page cache yet. Use `--preload`.
- **`check.py` reports FAIL after you changed C++ code**: `resize differs` points at
  `crop_resize`, `normalize differs` points at the stats, LUT or `normalize_chw`. Don't
  remove `-ffp-contract=off`.
