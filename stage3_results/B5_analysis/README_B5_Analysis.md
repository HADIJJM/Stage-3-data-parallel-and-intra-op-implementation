# B5 — Speed-up, efficiency, scalability and bottleneck analysis

**Member:** B5 (performance analysis)
**Inputs:** B3 Intel i5-12400F package and B4 Apple M4 package (24 full runs, 432 timed trials, 4,320 epoch rows)
**Re-benchmarking:** none. Every number below is recomputed from the raw `trials.csv` files.
**Cloud resources:** none used (all 24 runs are `location: local`).

Reproduce everything (tables, Markdown tables and figures) from the repository root:

```bash
python stage3_results/B5_analysis/b5_analysis.py
```

Only NumPy and matplotlib are needed (no PyTorch, no MNIST). The script reads the raw run folders,
validates them, and regenerates `tables/`, `figures/` and `b5_tables.md`.

---

## 1. Key findings

1. **Both strategies give a real speed-up on both CPUs, but far from linear.** At the largest size
   (N = 40,000), the best results against the sequential baseline are:
   - Intel: 2.67× with intra-op threads (p = 12) and 2.08× with data-parallel processes (p = 4).
   - M4: 1.51× with data-parallel processes (p = 6) and 1.34× with intra-op threads (p = 4).
   - The highest speed-up measured anywhere is 3.00× (Intel data-parallel, N = 1,000, p = 8).
2. **Efficiency falls quickly as p grows.** At N = 40,000, E drops from 0.80 to 0.09 (Intel
   data-parallel), from 0.82 to 0.22 (Intel intra-op) and from about 0.6 to 0.09 on the M4,
   going from p = 2 to p = 12.
3. **Data-parallel speed-up falls as the input size N grows. This is the opposite of what is
   usually expected.** On the Intel at p = 8 it goes from 3.00× at N = 1,000 to 1.63× at
   N = 40,000. Validation runs on a fixed 5,000 images every epoch. It scales very well (up to
   4.3×) but makes up 76% of the sequential time at N = 1,000 and only 7% at N = 40,000. As N
   grows, the training phase dominates, and that is where the communication cost is paid.
4. **The main bottleneck of data parallelism is the shared-memory gradient all-reduce.** Every
   rank writes a 3.37 MB gradient row and then sums all p rows itself, so the work per step grows
   with p while each rank's compute shrinks with 1/p. The all-reduce cost per optimizer step
   rises from 2.4 ms (p = 2) to 38.4 ms (p = 12) on the Intel. Its share of run time rises from
   5% to 54.5%.
5. **Intra-op threading on the Intel behaves like a fixed serial fraction (Amdahl).** The
   Karp-Flatt serial fraction stays almost constant at about 0.3 from p = 2 to p = 12, and the
   Amdahl fit gives f ≈ 0.30, a ceiling of about 3.3×. The Python per-image data loading,
   optimizer update and framework overhead are not parallelised by intra-op threads.
6. **The architecture matters as much as the method.**
   - The M4 runs the sequential code 1.8× faster than the Intel, which leaves less work to
     parallelise.
   - Its speed-up stops at the 4 performance cores (intra-op) or at 6 processes (data-parallel).
   - The Intel keeps gaining from hyper-threads with intra-op threads, but not with processes.
   - p = 12 oversubscribes the M4 (10 cores), and data-parallel p = 12 drops to about 1.05× on
     both machines.
7. **Correctness caveat.** The B2 intra-op correctness check **failed on the Intel for p ≥ 2**. The
   mismatch is at gradient level: 2.7e-4 against a 1e-5 tolerance, from step 9 on. All epoch-level
   loss/accuracy checks passed, and final validation accuracy stays within 0.3 percentage points.
   See §7.

---

## 2. Data, validation and method

### 2.1 Inputs and validation

| Machine | Package | CPU | Cores | OS / PyTorch backend |
|---|---|---|---|---|
| Intel | `member03_intel_i5-12400F/B3_Intel_Package` | Intel Core i5-12400F | 6 physical / 12 logical (SMT) | Windows, PyTorch 2.8.0+cpu with MKL-DNN |
| Apple M4 | `member04_apple_M4/B4_AppleM4_Package` | Apple M4 | 10 (4 performance + 6 efficiency), no SMT | macOS, PyTorch 2.8.0, MKL-DNN off |

Each machine has 2 strategies × 6 process/thread counts (p = 1, 2, 4, 6, 8, 12) × 6 sizes
(N = 1,000 … 40,000) × 3 repetitions, with 10 epochs per trial.

The script checks every run before using it (`tables/b5_input_validation.csv`). **All 24 runs pass
every check:**
- `checks.json` says completed, workload identical across repeats, and eligible.
- Status is `complete`, mode is `full`, location is `local`.
- Exactly 18 trials, 180 epoch rows and 6 summary rows.
- Each `summary.csv` mean equals the mean recomputed from `trials.csv`.
- The configuration equals the frozen Stage 1 `benchmark_config.json`.
- Dataset and split hashes equal `dataset_reference.json`.
- Thread settings match p (data-parallel workers use 1 thread each; intra-op uses p threads).
- The SHA-256 of `parallel_train.py`, `parallel_benchmark.py`, `baseline.py` and `benchmark.py`
  recorded by every run equals the files in this repository. The results were therefore produced
  by exactly the code on `main`.

### 2.2 Sequential baseline

Stage 1 result folders for these two machines are not available, so **the sequential baseline
T_seq(N) is the intra-op run with p = 1 on the same machine.**
- For that case `parallel_benchmark.py` calls the unchanged Stage 1 `benchmark.run_trial` with
  one intra-op thread and the frozen Stage 1 configuration (same sizes, epochs, seeds, warm-up
  and timing boundaries).
- It is the Stage 1 sequential program re-run in the same session and under the same conditions
  as the parallel runs. That is a fairer comparison than results collected weeks earlier.
- It also uses the corrected batch order from B2.
- Its final accuracies are identical to the data-parallel p = 1 run at every N on both machines.

Speed-up is also reported against each strategy's own p = 1 run (`speedup_vs_own_p1`).
Data-parallel p = 1 is 0.3–4% slower than the sequential baseline on the Intel and within 0.3%
of it on the M4. That is the framework's overhead (index loader, sharded fetch path and
replica checks), so the two speed-up definitions differ only slightly.

### 2.3 Formulas

| Quantity | Definition |
|---|---|
| Speed-up | S(p) = T_seq / T_p (mean total time of 3 repetitions) |
| Efficiency | E(p) = S(p) / p |
| Karp-Flatt serial fraction | e(p) = (1/S − 1/p) / (1 − 1/p). Constant e means a fixed serial fraction; rising e means overhead grows with p |
| Amdahl fit | least-squares f in 1/S = f + (1 − f)/p over 1 < p ≤ physical cores; ceiling = 1/f |
| Size model | T(N) = a + b·N per (machine, strategy, p): a = fixed cost (mostly validation), b = per-sample training cost |
| Phase speed-up | T_seq,train / T_p,train and T_seq,val / T_p,val |
| Communication share | rank-0 all-reduce time (including barrier wait) / total time |
| Speed-up uncertainty | ± S·√(CV_seq² + CV_p²) (first-order propagation of the two coefficients of variation) |

`comm_time_s` is measured on rank 0. It covers copying into the shared buffer, summing the p rows
and **waiting at both barriers for slower ranks**. Load imbalance therefore shows up as
communication time.

---

## 3. Sequential baseline (T_seq, mean ± SD of 3 runs)

| N | Intel total (s) | Intel train / val (s) | M4 total (s) | M4 train / val (s) |
|---:|---:|---:|---:|---:|
| 1,000 | 22.49 ± 0.91 | 5.40 / 17.09 | 10.91 ± 0.02 | 3.02 / 7.88 |
| 2,500 | 31.32 ± 0.77 | 13.57 / 17.74 | 15.47 ± 0.02 | 7.56 / 7.90 |
| 5,000 | 44.32 ± 0.23 | 26.73 / 17.59 | 22.99 ± 0.02 | 15.11 / 7.89 |
| 10,000 | 72.23 ± 2.09 | 55.53 / 16.70 | 38.12 ± 0.01 | 30.22 / 7.90 |
| 20,000 | 126.16 ± 1.69 | 109.45 / 16.70 | 68.41 ± 0.05 | 60.51 / 7.90 |
| 40,000 | 234.39 ± 1.92 | 217.86 / 16.54 | 128.81 ± 0.03 | 120.92 / 7.89 |

Sequential time is almost perfectly linear in N (R² ≥ 0.9998):
- **Intel:** T ≈ 17.5 s + 5.43 s per 1,000 images.
- **M4:** T ≈ 7.9 s + 3.02 s per 1,000 images.

The intercept is the fixed 5,000-image validation pass (10 epochs). The M4 is 1.8–2.1× faster
than the Intel on the same sequential code.

---

## 4. Speed-up and efficiency

Figures: `figures/b5_fig01_execution_time.png`, `b5_fig02_speedup_vs_p.png`,
`b5_fig03_efficiency_vs_p.png`. Full wide tables for every N are in `b5_tables.md` and
`tables/b5_<machine>_<strategy>_*_wide.csv`.

### 4.1 Largest input, N = 40,000

| Machine | Strategy | p=1 | p=2 | p=4 | p=6 | p=8 | p=12 |
|---|---|---:|---:|---:|---:|---:|---:|
| Intel | data-parallel: time (s) | 244.49 | 146.64 | **112.55** | 119.53 | 143.78 | 220.77 |
| Intel | data-parallel: S / E | 0.96 / 0.96 | 1.60 / 0.80 | **2.08** / 0.52 | 1.96 / 0.33 | 1.63 / 0.20 | 1.06 / 0.09 |
| Intel | intra-op: time (s) | 234.39 | 143.20 | 112.52 | 104.20 | 94.98 | **87.80** |
| Intel | intra-op: S / E | 1.00 / 1.00 | 1.64 / 0.82 | 2.08 / 0.52 | 2.25 / 0.37 | 2.47 / 0.31 | **2.67** / 0.22 |
| M4 | data-parallel: time (s) | 129.02 | 100.69 | 86.03 | **85.40** | 96.78 | 124.36 |
| M4 | data-parallel: S / E | 1.00 / 1.00 | 1.28 / 0.64 | 1.50 / 0.37 | **1.51** / 0.25 | 1.33 / 0.17 | 1.04 / 0.09 |
| M4 | intra-op: time (s) | 128.81 | 109.35 | **96.24** | 105.62 | 105.39 | 115.30 |
| M4 | intra-op: S / E | 1.00 / 1.00 | 1.18 / 0.59 | **1.34** / 0.33 | 1.22 / 0.20 | 1.22 / 0.15 | 1.12 / 0.09 |

### 4.2 Smallest input, N = 1,000

| Machine | Strategy | p=2 | p=4 | p=6 | p=8 | p=12 |
|---|---|---:|---:|---:|---:|---:|
| Intel | data-parallel S | 1.76 | 2.65 | 2.94 | **3.00** | 2.40 |
| Intel | intra-op S | 1.78 | 2.27 | 2.47 | 2.67 | **2.84** |
| M4 | data-parallel S | 1.47 | 1.77 | 2.05 | **2.11** | 1.89 |
| M4 | intra-op S | 1.33 | 1.63 | 1.61 | **1.66** | 1.55 |

### 4.3 Best configuration per size (`tables/b5_best_configuration.csv`)

- **Intel, data-parallel:** best at p = 4 for N ≥ 5,000 (S = 2.08–2.28). It moves to p = 6–8 for
  small N.
- **Intel, intra-op:** always best at p = 12 (S = 2.67–2.89). It is the faster strategy on the
  Intel for every N ≥ 2,500.
- **M4, data-parallel:** best at p = 6 (S = 1.51–1.85), or p = 8 at N = 1,000. It is the faster
  strategy on the M4 at every N.
- **M4, intra-op:** best at p = 4, the number of performance cores (S = 1.34–1.53), or p = 8 at
  N = 1,000.

The uncertainty of these speed-ups is small: one SD is at most ±0.10 for N = 40,000 and at most
±0.18 overall. The largest values are on the M4 at p = 2 with small N, and for Intel intra-op at
p = 12 with N = 1,000. See `speedup_vs_seq_sd` in `tables/b5_metrics_all.csv`. The trends
discussed here are larger than that.

---

## 5. Scalability across input size

Figures: `figures/b5_fig04_scalability_vs_N.png`, `b5_fig11_fixed_vs_per_sample_speedup.png`;
table T6 in `b5_tables.md`.

- **Data-parallel speed-up decreases as N increases on both machines.** On the Intel, p = 8 goes
  from 3.00× to 1.63× and p = 12 from 2.40× to 1.06×. On the M4, p = 8 goes from 2.11× to 1.33×.
- **Intra-op speed-up on the Intel is nearly independent of N** (p = 12: 2.84× to 2.67×). On the
  M4 it falls slowly (p = 4: 1.63× to 1.34×).

The size model T(N) = a + b·N explains this. It fits every configuration with R² ≥ 0.9997, and it
splits each run into two parts:
- The **fixed term a** is the 5,000-image validation pass. It is embarrassingly parallel (static
  shards, one 3-number reduction per epoch), and its speed-up reaches 4.1× (Intel data-parallel,
  p = 8).
- The **per-sample term b** is training. Its speed-up is limited to 2.03× (Intel data-parallel,
  p = 4), 2.65× (Intel intra-op, p = 12), 1.48× (M4 data-parallel, p = 4) and 1.32× (M4 intra-op,
  p = 4).

At N = 1,000 the well-scaling validation is 72–76% of the sequential time. At N = 40,000 it is
6–7%,
so the overall speed-up converges to the speed-up of b. **The large-N values are therefore the
honest measure of training scalability. The small-N values are lifted by the validation phase.**

Gustafson-style gains do not appear because a larger N adds **more optimizer steps of the same
size**, not larger steps. The global batch is fixed at 128, so each rank always processes a
micro-batch of 128/p images and then exchanges the full 421,642-parameter gradient. The
compute-to-communication ratio per step is set by the batch size and p, not by N. In other words,
this is strong scaling at a fixed batch.

---

## 6. Cross-architecture comparison

Figures: `figures/b5_fig05_cross_architecture_speedup.png`,
`b5_fig12_sequential_vs_best_parallel.png`.

| | Intel i5-12400F | Apple M4 |
|---|---|---|
| Sequential, N = 40,000 | 234.4 s | 128.8 s (1.82× faster) |
| Best parallel, N = 40,000 | 87.8 s (intra-op, p = 12) | 85.4 s (data-parallel, p = 6) |
| Best speed-up, N = 40,000 | 2.67× | 1.51× |
| Best strategy | intra-op threads (N ≥ 2,500) | data-parallel processes (all N) |
| Best intra-op p | 12 (uses SMT) | 4 (= performance cores) |
| Best data-parallel p | 4 (N ≥ 5,000) | 6 |

- **Absolute time:** the M4 is much faster sequentially. With the best parallel setting both
  machines end up at about the same time (85–88 s at N = 40,000), so the Intel recovers its gap
  through better parallel scaling.
- **Relative scaling:** the Intel scales better. The M4 has less sequential work left to divide
  against the same fixed costs. Its 6 efficiency cores are slower than its 4 performance cores, so
  any synchronised step waits for the slowest core. And its PyTorch build has MKL-DNN disabled.
- **SMT:** on the Intel, intra-op threads keep gaining past the 6 physical cores (2.25× at
  p = 6 → 2.67× at p = 12). Data-parallel processes lose speed past p = 4–6, because every extra
  process adds all-reduce traffic while a hyper-thread adds little compute.
- **Variability:** on the M4, CV is above 5% only at p = 2 (7.0–13.6%, 9 of the 12 flagged
  rows). This fits the macOS scheduler placing the two workers on different core types. All other
  M4 rows are ≤ 2.7%. Three Intel rows are just above 5% (max 5.8%), at p = 1 and p = 4 for N ≤ 2,500. B3's
  README says "mostly < 3%". That is true for most rows but not all of them, so the flagged rows
  are listed in `tables/b5_cv_flags.csv`. No runs were discarded.

---

## 7. Bottleneck analysis

Figures: `figures/b5_fig06_time_breakdown_N40000.png`, `b5_fig07_karp_flatt.png`,
`b5_fig08_phase_speedup.png`, `b5_fig09_communication_share.png`,
`b5_fig10_allreduce_ms_per_step.png`; tables T4, T5 and T7 in `b5_tables.md`.

### 7.1 Gradient all-reduce: the main limit of data parallelism

At N = 40,000 (Intel data-parallel):

| p | training compute (s) | all-reduce + wait (s) | validation (s) | comm share | ms per step |
|---:|---:|---:|---:|---:|---:|
| 1 | 227.5 | 0.0 | 17.0 | 0% | – |
| 2 | 130.3 | 7.4 | 9.0 | 5.0% | 2.4 |
| 4 | 87.0 | 19.8 | 5.8 | 17.6% | 6.3 |
| 6 | 76.4 | 38.6 | 4.5 | 32.3% | 12.3 |
| 8 | 82.6 | 57.2 | 4.0 | 39.8% | 18.3 |
| 12 | 96.6 | 120.3 | 3.9 | 54.5% | 38.4 |

Note: `comm_time_s` also includes the one small all-reduce at the end of each validation pass and
its barrier wait (`finish()` in `evaluate`). "Training compute" (train − comm) is therefore
slightly underestimated, and that validation wait appears in both the communication and validation
columns. The totals are exact, and the error is bounded by the validation time, so no conclusion
changes. The same applies to fig06.

The M4 shows the same pattern: 11.5% → 16.0% → 33.6% → 36.3% → 64.2% for p = 2 → 12, and
3.7 → 25.5 ms per step.

Why the all-reduce grows with p:
- In `SharedComm.all_reduce` each rank writes its float64 gradient row (421,642 × 8 B = 3.37 MB),
  waits at a barrier, then **reads and sums all p rows itself**, and waits at a second barrier.
- All p ranks do the full reduction redundantly, so per step the machine moves about p·(p+1)
  rows: 20 MB at p = 2 and 526 MB at p = 12.
- At N = 40,000 the estimated throughput levels off at about 11–14 GB/s (Intel) and 15–22 GB/s
  (M4) for p ≥ 4, while the time per step keeps growing. That fits a reduction limited by shared memory bandwidth.
- Meanwhile each rank's compute per step shrinks only with 1/p, and the gradient is converted
  float32 → float64 → float32 every step.
- So the all-reduce cost per step grows roughly linearly with p while the useful work per rank
  falls. That is why the Karp-Flatt e for data parallelism **rises** with p (Intel, N = 40,000:
  0.25 → 0.31 → 0.41 → 0.56 → 0.94), which is the signature of overhead that grows with p.

Training compute also stops improving after p = 6 on the Intel (76 s → 97 s at p = 12):
- hyper-threads share a core's execution units and caches;
- micro-batches of about 11 images use the convolution kernels less efficiently;
- rank 0's compute is also slowed while other ranks saturate memory bandwidth.

### 7.2 Fixed validation cost and the serial fraction (Amdahl)

Validation of 5,000 images per epoch costs 16.5–17.7 s (Intel) and 7.9 s (M4) per trial in the
sequential baseline. It is perfectly divisible, and its phase speed-up is the best in the study
(`b5_fig08`):
- Intel data-parallel: 4.29× at p = 12.
- M4 data-parallel: 3.03× at p = 8–12.

So validation is not a bottleneck in itself. It does make small-N results look better than the
training scalability really is (see §5).

For intra-op threads, the parts of each step that the threads cannot parallelise act as a fixed
serial fraction:
- per-image `ToTensor` conversion and collation in Python;
- the Adam update on small tensors;
- Python and operator-dispatch overhead.

On the Intel at N = 40,000 the Karp-Flatt e is flat at 0.22–0.33 for p = 2–12, and the Amdahl
fit gives
f = 0.25–0.31, a ceiling of 3.3–4.0×. The measured 2.67–2.89× at p = 12 is close to that ceiling.
Data parallelism avoids this particular limit, because each process loads and converts only its
own shard of the batch. That is why it wins at small N on the Intel and at all N on the M4.

### 7.3 CPU utilisation: busy is not the same as useful

`cpu_wall_ratio / p` (CPU seconds per wall second per worker) shows how hard the cores work:
- **Intel intra-op:** utilisation is 0.97–1.00 at every p, yet efficiency at p = 12 is 0.22. The
  OpenMP threads keep spinning (busy-waiting) between parallel regions. Total CPU-seconds reach
  4.4× the sequential run for a 2.67× speed-up.
- **M4 intra-op:** utilisation drops to 0.52 at p = 4 and 0.21 at p = 12. Extra threads mostly
  sit idle, which fits the speed-up stopping at the 4 performance cores.
- **Data-parallel:** utilisation is 0.89–0.99 on the Intel. The all-reduce summation is real CPU
  work, not idle waiting.

### 7.4 Hardware and platform effects

- **Physical vs logical cores (Intel):** p = 8 and 12 run on SMT siblings. They help intra-op a
  little and hurt data-parallel a lot.
- **Heterogeneous cores (M4):** with 4 performance + 6 efficiency cores, a synchronous step waits
  for the slowest worker, and the wait is charged to communication time. Intra-op peaks at p = 4.
- **Oversubscription (M4, p = 12 > 10 cores):** data-parallel falls to 1.04× and comm share
  rises to 64%.
- **Backend:** MKL-DNN is enabled on the Intel build and disabled on the macOS build. The
  cross-machine comparison therefore measures hardware **and** software stack, as B4 noted.

### 7.5 Framework overhead at p = 1

Data-parallel p = 1 is 0.3–4% slower than the sequential program on the Intel (0.96× at
N = 40,000) and within 0.3% of it on the M4. The extra work is the index loader, per-shard fetch and
replica hash checks. It is small but sets the starting point of the data-parallel curves.

---

## 8. Correctness and data quality

Correctness checks were run by B3/B4 with the B2 checker (`tables/b5_correctness_checks.csv`,
table T8):

| Machine | Data-parallel (p = 1, 2, 4, 8) | Intra-op |
|---|---|---|
| Intel | PASS, max gradient error 2.7e-7 | p = 1 PASS; **p = 2, 4, 6, 8, 12 FAIL** |
| M4 | PASS, max gradient error 2.5e-7 | PASS (p = 1, 2, 4, 8), error 0 |

Details of the Intel intra-op failure:
- **Every** p ≥ 2 fails at the same steps (9–16) with the same maximum gradient difference of
  2.7e-4 and parameter difference of 2.6e-4. The tolerance is 1e-5 + 1e-3·|reference| for
  gradients and 1e-4 + 1e-3·|reference| for parameters.
- **No epoch-level check failed.** Training and validation loss and accuracy stay within
  tolerance in both epochs.
- In the full runs, final validation accuracy across all p stays within 0.3 percentage points of
  the sequential run (N = 40,000: 0.9852–0.9878 vs 0.9870), and repeats are bit-identical within
  each p.
- p = 1 matches exactly, and the M4 build (MKL-DNN off) shows zero difference at every p. This
  suggests that the Intel MKL-DNN kernels sum in a different order once they have more than one
  thread, and that float32 drift then grows along the independent training trajectory.

**Implication:** the Intel intra-op timings are valid measurements of a deterministic and
repeatable workload. However, intra-op on the Intel does **not** meet the team's own step-level
equivalence criterion. The B2 rules say not to loosen tolerances after the fact, so this should be
reported as a limitation (B9). Possible further checks: compare against a reference run at the
same thread count, or run the check with `torch.backends.mkldnn.enabled = False`.

---

## 9. Cost-aware comparison

**No cloud resources or cloud funding were used.** All experiments ran on members' own computers,
so there is no monetary cost to compare.

As a resource-cost proxy that needs no price assumptions, CPU-seconds consumed relative to the
sequential run are shown below (column `cpu_seconds_vs_seq`; on a per-core billed machine the
cost multiplier would be p·T_p / T_seq = 1/E):

| N = 40,000 | Speed-up | CPU-seconds vs sequential | Reading |
|---|---:|---:|---|
| Intel data-parallel p = 4 | 2.08× | 1.79× | best time/resource balance on the Intel |
| Intel intra-op p = 4 | 2.08× | 1.92× | same time, slightly more CPU |
| Intel intra-op p = 12 | 2.67× | 4.44× | fastest on the Intel, but 4.4× the CPU |
| Intel data-parallel p = 12 | 1.06× | 10.6× | worst: almost no gain for 10× the CPU |
| M4 intra-op p = 4 | 1.34× | 1.55× | cheapest speed-up on the M4 |
| M4 data-parallel p = 6 | 1.51× | 3.06× | fastest on the M4 |

The fastest setting is never the most resource-efficient one. Past about p = 4 each extra worker
buys little time at a high CPU cost.

---

## 10. Implications and suggested improvements (input for Discussion / Future Work)

1. **Replace the all-to-all shared-memory reduction:**
   - use a reduce-scatter + all-gather (ring) or tree all-reduce so each rank moves about 2× the
     gradient instead of p×, e.g. `torch.distributed` with the Gloo backend;
   - keep the buffer in float32, halving the traffic;
   - overlap the reduction with the backward pass (bucketed gradients).
2. **Raise the compute per communication step:** use a larger global batch or gradient
   accumulation so each all-reduce covers more images (this changes the training recipe and
   needs re-validation).
3. **Remove the serial input pipeline:** convert MNIST to tensors once (untimed) or use DataLoader
   workers, so neither strategy is limited by per-image Python conversion.
4. **Hybrid parallelism:** a few processes × a few intra-op threads each, e.g. 2–3 processes × 2
   threads on the 6-core Intel, to combine both strategies within the physical core count.
5. **Pin workers to cores of the same type:** on hybrid CPUs (M4) restrict p to the performance
   cores to avoid stragglers. On SMT CPUs keep data-parallel p ≤ physical cores.
6. **Re-examine intra-op numerical equivalence on MKL-DNN** (§8) before claiming identical
   results for the Intel intra-op runs.

---

## 11. Files

| Path | Contents |
|---|---|
| `b5_analysis.py` | the analysis script (validation, metrics, models, tables, figures) |
| `b5_tables.md` | all generated tables in Markdown (T1–T9), ready to paste into the report |
| `tables/b5_metrics_all.csv` | one row per machine × strategy × p × N with every metric |
| `tables/b5_<machine>_<strategy>_{time_s,speedup_vs_seq,efficiency_vs_seq,speedup_vs_own_p1}_wide.csv` | N × p tables |
| `tables/b5_best_configuration.csv` | best p per machine, strategy and N |
| `tables/b5_amdahl_fit.csv`, `tables/b5_size_model.csv` | Amdahl fit and T(N) = a + b·N fits |
| `tables/b5_input_validation.csv` | per-run acceptance checks (24/24 pass) |
| `tables/b5_correctness_checks.csv` | B2 correctness-check outcomes from B3/B4 |
| `tables/b5_cv_flags.csv` | rows with CV > 5% |
| `figures/b5_fig01` … `b5_fig12` | 300-dpi PNG figures (see the list below) |

| Figure | Shows |
|---|---|
| fig01 | execution time vs p (log scale), per machine and strategy |
| fig02 | speed-up vs p against the sequential baseline, with the ideal line |
| fig03 | efficiency vs p |
| fig04 | scalability: speed-up vs N at fixed p |
| fig05 | Intel vs M4 speed-up at N = 1,000 and N = 40,000 |
| fig06 | time breakdown at N = 40,000: training, all-reduce + wait, validation |
| fig07 | Karp-Flatt serial fraction vs p |
| fig08 | training-phase vs validation-phase speed-up |
| fig09 | communication share of run time (data-parallel) |
| fig10 | all-reduce time per optimizer step vs p |
| fig11 | speed-up of the fixed and per-sample cost terms |
| fig12 | sequential vs best parallel time per N, with the best p |

Line charts show N = 1,000, 5,000, 20,000 and 40,000 for readability. Every table includes all
six sizes.
