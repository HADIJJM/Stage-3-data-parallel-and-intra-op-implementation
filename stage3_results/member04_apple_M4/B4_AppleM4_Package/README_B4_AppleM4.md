# B4 — CPU Architecture 2: Apple Silicon

**Member:** 04
**CPU:** Apple M4 (10 cores: 4 performance + 6 efficiency; 10 logical processors, no SMT)
**RAM:** 16 GiB
**OS:** macOS 26.0.1 (arm64)
**PyTorch:** 2.8.0 (CPU build; OpenMP, Accelerate BLAS, **USE_MKLDNN=OFF**, USE_MKL=OFF)
**Python:** 3.11.16
**Run date:** 2026-12-08
**Release:** stage1-member6-v1.0.0
**Conditions:** plugged in (AC power), heavy apps closed, sleep prevented with `caffeinate`, run unattended.

## What this package contains

| File | Contents |
|---|---|
| `b4_apple_m4_all_summaries.csv` | All 72 summary rows (2 strategies x 6 proc counts x 6 sizes) |
| `b4_apple_m4_dataparallel_wide.csv`, `b4_apple_m4_intraop_wide.csv` | Mean total time (s), sizes x procs |
| `b4_apple_m4_dataparallel_speedup.csv`, `b4_apple_m4_intraop_speedup.csv` | S(p) = T(1)/T(p) |
| `b4_apple_m4_dataparallel_efficiency.csv`, `b4_apple_m4_intraop_efficiency.csv` | E(p) = S(p)/p |
| `raw_results_parallel/` | Original per-run folders and the two correctness checks |

Same layout and definitions as Member 3's B3 Intel package.

## Experiment parameters (identical to B3)

Train sizes 1 000 / 2 500 / 5 000 / 10 000 / 20 000 / 40 000; seeded 5 000-image validation split; 10 epochs; 3 repetitions; batch size 128; Adam lr 0.001; seed 42; CPU float32; procs 1, 2, 4, 6, 8, 12; strategies `dataparallel` and `intraop`. Commands: `parallel_benchmark.py --member 4 --mode full --strategy <s> --procs <p>`.

## Correctness (B2)

- All 12 full runs: `completed: true`, `workload_identical: true`, `eligible_for_team_comparison: true`, status `complete`.
- Correctness checks (p=1,2,4,8, run before benchmarking) both **passed**: dataparallel max gradient diff 2.5e-07 (tolerance 1e-5); intraop 0.0.

## Headline results (Apple M4)

### Dataparallel — mean total time (s)
| size  | p=1 | p=2 | p=4 | p=6 | p=8 | p=12 |
|------:|------:|------:|------:|------:|------:|------:|
|  1000 | 10.94 | 7.42 | 6.15 | 5.31 | 5.16 | 5.77 |
|  2500 | 15.46 | 10.85 | 9.25 | 8.35 | 8.68 | 10.39 |
|  5000 | 23.02 | 16.60 | 14.44 | 13.54 | 14.67 | 18.16 |
| 10000 | 38.16 | 27.93 | 24.86 | 23.83 | 26.53 | 33.49 |
| 20000 | 68.56 | 52.08 | 45.46 | 44.41 | 50.28 | 64.19 |
| 40000 | 129.02 | 100.69 | 86.03 | 85.40 | 96.78 | 124.36 |

### Intraop — mean total time (s)
| size  | p=1 | p=2 | p=4 | p=6 | p=8 | p=12 |
|------:|------:|------:|------:|------:|------:|------:|
|  1000 | 10.91 | 8.22 | 6.70 | 6.77 | 6.57 | 7.01 |
|  2500 | 15.47 | 12.09 | 10.12 | 10.58 | 10.49 | 11.16 |
|  5000 | 22.99 | 18.33 | 15.84 | 16.85 | 16.81 | 18.07 |
| 10000 | 38.12 | 30.85 | 27.17 | 29.47 | 29.23 | 31.95 |
| 20000 | 68.41 | 56.23 | 49.94 | 54.69 | 54.55 | 59.74 |
| 40000 | 128.81 | 109.35 | 96.24 | 105.62 | 105.39 | 115.30 |

### Speed-up S(p)=T(1)/T(p), dataparallel
| size  | p=1 | p=2 | p=4 | p=6 | p=8 | p=12 |
|------:|------:|------:|------:|------:|------:|------:|
|  1000 | 1.00 | 1.48 | 1.78 | 2.06 | 2.12 | 1.90 |
|  2500 | 1.00 | 1.42 | 1.67 | 1.85 | 1.78 | 1.49 |
|  5000 | 1.00 | 1.39 | 1.59 | 1.70 | 1.57 | 1.27 |
| 10000 | 1.00 | 1.37 | 1.54 | 1.60 | 1.44 | 1.14 |
| 20000 | 1.00 | 1.32 | 1.51 | 1.54 | 1.36 | 1.07 |
| 40000 | 1.00 | 1.28 | 1.50 | 1.51 | 1.33 | 1.04 |

### Speed-up S(p)=T(1)/T(p), intraop
| size  | p=1 | p=2 | p=4 | p=6 | p=8 | p=12 |
|------:|------:|------:|------:|------:|------:|------:|
|  1000 | 1.00 | 1.33 | 1.63 | 1.61 | 1.66 | 1.55 |
|  2500 | 1.00 | 1.28 | 1.53 | 1.46 | 1.47 | 1.39 |
|  5000 | 1.00 | 1.25 | 1.45 | 1.36 | 1.37 | 1.27 |
| 10000 | 1.00 | 1.24 | 1.40 | 1.29 | 1.30 | 1.19 |
| 20000 | 1.00 | 1.22 | 1.37 | 1.25 | 1.25 | 1.14 |
| 40000 | 1.00 | 1.18 | 1.34 | 1.22 | 1.22 | 1.12 |

Efficiency tables are in the CSV files.

## Observations for B5

- **Peak speedup is modest on the M4:** dataparallel 1.51x at p=6 (N=40 000), intraop 1.34x at p=4. B3 Intel reached 2.17x (dataparallel, p=4) and 2.67x (intraop, p=12).
- **The M4 sequential baseline is much faster** (p=1, N=40 000: ~129 s vs 244 s on the i5-12400F), leaving less compute to parallelize against fixed overheads.
- **Dataparallel peaks at p=6, then degrades**; at p=12 (more processes than the 10 cores) speedup is only 1.04x at N=40 000. All-reduce communication dominates there (e.g. N=20 000, p=12: ~41 s of ~64 s total).
- **Intraop does not keep scaling.** It peaks at p=4 (the number of performance cores) and is flat or slightly worse beyond. B3 Intel kept improving to p=12 using hyperthreading; the M4 has no SMT and its 6 efficiency cores are slower.
- Efficiency falls steadily with p (dataparallel N=40 000: 0.64 at p=2 to 0.09 at p=12).

## Caveats

- **p=12 oversubscribes the M4** (12 > 10 cores). It was kept so the sweep matches B3.
- **Platform differences:** this PyTorch build has MKLDNN off (Apple build), unlike B3's MKL-DNN build, so cross-architecture timings reflect hardware plus backend. Exact model hashes need not match across platforms.
- **Variability:** 9 of 72 summary rows exceed the 5% CV screen (max 13.6%). All are at **p=2** (dataparallel N<=10 000; intraop N<=20 000), where larger sizes are mostly under 5%. Likely cause: macOS scheduling the 2 workers/threads across performance vs efficiency cores. Raw results are kept unchanged, none discarded.
- The local data-directory path in the run metadata was replaced with `<repo>/data` before committing; no other values were changed.
