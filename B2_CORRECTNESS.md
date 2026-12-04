# B2: correctness, debugging and synchronization

B2 verifies the sequential and CPU parallel implementations; B3–B5 collect
performance measurements on multiple CPUs and analyze them. Correctness timings
include diagnostic work and must never be used for speedup claims.

## Changes

- Replaced standalone `randperm` with an index DataLoader using the baseline's
  generator, shuffle, batch size and zero-worker settings. This preserves the
  iterator's base-seed draw and sampler RNG consumption across epochs. Each rank
  still loads/transforms only its shard of the global batch.
- Compare with `baseline.train_one_epoch` and `baseline.evaluate_model`, rather
  than treating the one-process parallel implementation as the reference.
- Check global batch indices and initial weights. For data parallelism, compare
  every reduced gradient and Adam update against a full-batch calculation from
  the same current weights and copied optimizer state. This separates update
  errors from accumulated float32 differences across independent trajectories.
- Compare every epoch's training/validation losses and accuracies with an
  independent sequential run. Record the maximum parameter difference between
  trajectories as a diagnostic; it does not by itself decide acceptance.
- Enforce byte-identical model hashes across all data-parallel ranks after every
  diagnostic step and at the end of every normal trial (outside epoch timers).
- Preserve both barriers protecting each shared-buffer operation. Worker errors
  abort the barrier to wake peers; broken/timed-out barriers produce explicit
  errors. The parent unlinks shared memory in `finally` after workers exit.
- Include the seed in the cached MNIST split key. Buffer-size inspection no
  longer changes the caller's random state.
- Apply intra-op thread settings before collecting metadata. Validate the dataset
  before benchmark runs; persist completion/replay checks and source hashes.
- Reject invalid/duplicate worker counts and prevent synthetic data or a relaxed
  environment from being used by the benchmark CLI. Refuse nonempty worker output
  folders, so stale output cannot be mistaken for a successful run.

`baseline.py`, `benchmark.py`, the Stage 1 manifest/configuration, and its original
contract tests remain byte-for-byte unchanged. Stage 3 sources are fingerprinted
in the new result metadata. Existing Stage 3 results used a different batch order
and should be recollected before making controlled baseline comparisons.

## Running checks

Use the pinned environment described in README.md when available. From the repo:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python parallel_benchmark.py --check --strategy dataparallel --procs 1 2 4 8
.venv/bin/python parallel_benchmark.py --check --strategy intraop --procs 1 2 4 8
```

MNIST must be downloaded first (`benchmark.py --prepare-data` in the pinned
environment). Both check commands use 1,000 training images, two epochs, batch
size 128 and the standard seeded 5,000-image validation split. Data-parallel
checks save per-step snapshots under `results_parallel/check_*/p*/audit.pt`.
The machine-readable `correctness.json` records tolerances, configuration,
software/hardware, source hashes and pass/fail details. Failure exits nonzero.

For offline code testing only:

```bash
.venv/bin/python parallel_benchmark.py --check --synthetic --procs 1 2 4 8
```

If the exact pinned runtime is unavailable, add `--diagnostic-only` to a check
command. This bypasses version matching only for correctness diagnostics, records
all actual versions, and is rejected for smoke/full performance runs. CPU-only
execution and original release-file verification still apply. An alternative
local setup used for this B2 validation was:

```bash
uv venv --python 3.11.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt torch==2.8.0 torchvision==0.23.0
.venv/bin/python -c 'from baseline import prepare_mnist; prepare_mnist(download=True)'
.venv/bin/python parallel_benchmark.py --check --diagnostic-only --procs 1 2 4 8
```

The last download command supports a diagnostic environment; normal benchmarks
still require the pinned Python version and packages. On Windows use
`.venv\Scripts\python.exe` in place of `.venv/bin/python`; see README.md for the
platform-specific CPU PyTorch install commands.

## Acceptance rules

| Check | Requirement |
|---|---|
| Batch indices / first model weights | Exact equality with sequential |
| Data-parallel reduced gradients, same current state | `abs(error) <= 1e-5 + 1e-3 * abs(reference)` for every value |
| Data-parallel Adam parameters, same current state | `abs(error) <= 1e-4 + 1e-3 * abs(reference)` for every value |
| Intra-op gradients / parameters vs sequential trajectory | Same elementwise limits as above |
| Each epoch's training/validation loss | `abs(error) <= 1e-4 + 1e-3 * abs(reference)` |
| Each epoch's training/validation accuracy | Absolute difference <= 0.005 (0.5 percentage points) |
| Values | Finite; expected shapes and step/epoch counts |
| Model replicas within one parallel run | Byte-identical SHA-256 hashes |

These are engineering acceptance thresholds for this float32 CNN, not a guarantee
of bitwise equality between CPU architectures. Gradient summation order changes
with sharding. Adam can amplify small changes near zero gradients, and ReLU/max
pooling can change gradient paths. A failed check remains a failure requiring
investigation; do not loosen limits merely to make a different machine pass.

The shared-memory protocol has two synchronization points: all ranks finish
writing before any rank reads, and all ranks finish reading before any rank
reuses the buffer. All ranks sum in the same order. Empty local batches still
participate with zero gradients and receive the global gradient before Adam.
Stress tests exercise repeated all-reduce/broadcast calls with varying sizes and
uneven arrivals. They also deliberately corrupt a replica, abort a barrier and
omit a peer. Passing these checks is evidence for the exercised cases, not a
proof that every possible schedule is race-free.

## Handoff

See `validation_b2/REPORT.md` for observed results and limitations. The new tests
also cover non-divisible global batches, a one-image final batch with empty ranks,
seeded shuffle over multiple epochs, deterministic replay and rejection of
corrupted gradients/weights even when accuracy matches. Correctness checks test
intra-op independently when `--strategy intraop` is selected.
