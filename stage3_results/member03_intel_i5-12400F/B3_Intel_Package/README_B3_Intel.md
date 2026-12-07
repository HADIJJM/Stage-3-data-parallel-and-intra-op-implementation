# B3 — CPU Architecture 1: Intel

**Member:** 03
**CPU:** 12th Gen Intel(R) Core(TM) i5-12400F (6 physical cores / 12 logical processors)
**RAM:** 31.78 GiB
**OS:** Windows 10 build 26300 (x64)
**PyTorch:** 2.8.0+cpu  (MKL-DNN + OpenMP + AVX2, USE_CUDA=0)
**Python:** 3.11.16
**Run date:** 2026-12-07
**Release:** stage1-member6-v1.0.0

## What this package contains

| File | Contents |
|---|---|
| `b3_intel_all_summaries.csv` | All 72 summary rows (2 strategies × 6 proc counts × 6 sizes) |
| `b3_intel_dataparallel_wide.csv` | Wide table: mean total time (s), sizes × procs |
| `b3_intel_intraop_wide.csv` | Wide table: mean total time (s), sizes × procs |
| `b3_intel_dataparallel_speedup.csv` | S(p) = T(1)/T(p) |
| `b3_intel_intraop_speedup.csv` | S(p) = T(1)/T(p) |
| `b3_intel_dataparallel_efficiency.csv` | E(p) = S(p)/p |
| `b3_intel_intraop_efficiency.csv` | E(p) = S(p)/p |
| `raw_results_parallel/` | Original per-run folders (checks.json, environment.json, trials.csv, epochs.csv, summary.csv, raw.json) |

## Experiment parameters (frozen by Stage 1 config)

- Train sizes: 1 000, 2 500, 5 000, 10 000, 20 000, 40 000
- Validation: seeded 5 000-image split
- Epochs: 10 per trial
- Repetitions: 3 per (size, procs, strategy)
- Batch size: 128
- Learning rate: 0.001 (Adam, PyTorch defaults)
- Seeds: 42 for Python/NumPy/PyTorch/split/shuffle
- Procs swept: 1, 2, 4, 6, 8, 12
- Strategies: `dataparallel` (multiprocessing + shared-memory all-reduce), `intraop` (PyTorch intra-op OpenMP/MKL-DNN threads)

## Correctness (B2)

All 12 full runs passed:
- `completed: true`
- `workload_identical: true`  (all 3 repeats produced identical model hashes)
- `eligible_for_team_comparison: true`

Dataparallel correctness check (p=1,2,4,8): all passed, max gradient diff 2.7e-07 (tolerance 1e-5).

## Headline results (Intel i5-12400F)

### Dataparallel — mean total time (s)
| size  | p=1   | p=2   | p=4   | p=6   | p=8   | p=12  |
|------:|------:|------:|------:|------:|------:|------:|
|  1000 |  22.94|  12.77|   8.49|   7.64|   7.49|   9.38|
|  2500 |  31.61|  18.05|  12.52|  12.22|  12.97|  17.72|
|  5000 |  44.68|  27.25|  19.40|  19.52|  21.91|  31.60|
| 10000 |  72.44|  44.39|  32.74|  33.80|  39.27|  58.63|
| 20000 | 127.42|  78.32|  59.84|  62.64|  74.33| 114.69|
| 40000 | 244.49| 146.64| 112.55| 119.53| 143.78| 220.77|

### Intraop — mean total time (s)
| size  | p=1   | p=2   | p=4   | p=6   | p=8   | p=12  |
|------:|------:|------:|------:|------:|------:|------:|
|  1000 |  22.49|  12.63|   9.90|   9.11|   8.43|   7.93|
|  2500 |  31.32|  17.67|  14.06|  12.87|  11.86|  10.82|
|  5000 |  44.32|  25.61|  20.51|  18.81|  17.63|  15.92|
| 10000 |  72.23|  42.75|  33.83|  30.63|  28.80|  26.14|
| 20000 | 126.16|  75.48|  60.37|  56.24|  49.85|  46.67|
| 40000 | 234.39| 143.20| 112.52| 104.20|  94.98|  87.80|

### Speed-up at N=40 000 (largest size)
| procs | dataparallel | intraop |
|------:|-------------:|--------:|
| 1     | 1.00         | 1.00    |
| 2     | 1.67         | 1.64    |
| 4     | 2.17         | 2.08    |
| 6     | 2.05         | 2.25    |
| 8     | 1.70         | 2.47    |
| 12    | 1.11         | 2.67    |

## Observations handed to B5

- **Dataparallel peaks at p=4 (~2.2x)** and degrades beyond physical cores (6). At p=12 it is slower than p=4 due to all-reduce synchronization overhead on oversubscribed threads.
- **Intraop scales monotonically up to p=12 (~2.7x on large N)**. MKL-DNN OpenMP threads benefit from hyperthreading more than process-level parallelism does.
- **Efficiency drops with scale** (classic): dataparallel from ~0.9 at p=2 down to ~0.09 at p=12; intraop from ~0.9 down to ~0.22.
- All CV% stay very low across trials (mostly < 3%), indicating clean, repeatable timings.

Ready for cross-architecture comparison with B4 (AMD).
