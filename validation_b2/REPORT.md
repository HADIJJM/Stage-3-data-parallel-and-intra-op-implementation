# B2 validation report

Validated on 4 December 2026 against the Stage 3 code in this change.

## Environment

Apple M3, macOS ARM64, 8 physical/logical CPU cores. Python 3.11.14; PyTorch 2.8.0; torchvision 0.23.0; NumPy 1.26.4. All configured package versions match; only Python differs from the pinned 3.11.16. The installed uv could not obtain that exact Python build. These checks explicitly used `--diagnostic-only`; they are correctness evidence, not official performance results. Full runtime and source SHA-256 values are included in each JSON file.

## Automated tests

**18 tests passed.** See [tests.log](tests.log). This includes the six unchanged Stage 1 contract tests and twelve B2 tests: matching multi-epoch shuffle; exact shard coverage; RNG-preserving buffer sizing; corrupted gradient/parameter rejection; divergent-replica rejection on all ranks; shared-buffer reuse with uneven arrivals; aborted/missing peers; actual worker failure propagation and shared-memory unlinking; uneven/empty-shard training and deterministic replay; CLI restrictions; and applied-thread metadata.

## Sequential versus parallel correctness

MNIST checks use 1,000 training images, the verified 5,000-image validation split, two epochs, seed 42, global batch 128, and 16 optimizer steps per configuration. Synthetic checks use 1,000 training and 101 validation samples. Each check compares every epoch's training/validation loss and accuracy. Data-parallel gradient/update comparisons use identical current states; intra-op comparisons use independent sequential trajectories. All checks include exact initial weights and batch order.

| Dataset / strategy | Workers | Result | Max gradient error | Max parameter error | Trajectory parameter difference (diagnostic) |
|---|---:|---|---:|---:|---:|
| mnist_dataparallel | 1 | PASS | 0 | 0 | 0 |
| mnist_dataparallel | 2 | PASS | 8.94e-08 | 1.1e-06 | 4.64e-06 |
| mnist_dataparallel | 4 | PASS | 8.94e-08 | 1.01e-06 | 9.93e-05 |
| mnist_dataparallel | 8 | PASS | 1.04e-07 | 7.25e-07 | 3.92e-06 |
| mnist_intraop | 1 | PASS | 0 | 0 | 0 |
| mnist_intraop | 2 | PASS | 0 | 0 | 0 |
| mnist_intraop | 4 | PASS | 0 | 0 | 0 |
| mnist_intraop | 8 | PASS | 0 | 0 | 0 |
| synthetic_dataparallel | 1 | PASS | 0 | 0 | 0 |
| synthetic_dataparallel | 2 | PASS | 4.38e-08 | 4.09e-07 | 0.00226 |
| synthetic_dataparallel | 4 | PASS | 4e-08 | 1.25e-06 | 0.00024 |
| synthetic_dataparallel | 8 | PASS | 1.79e-06 | 1.37e-06 | 0.00024 |

Detailed acceptance rules and commands are in [B2_CORRECTNESS.md](../B2_CORRECTNESS.md). Matching-state checks avoid conflating accumulated float32 trajectory drift with an incorrect gradient reduction. The engineering tolerances were not loosened after observing drift.

## Synchronization findings

No shared-buffer read/write race was observed in the exercised schedules. The original two-barrier protocol is retained. Failure handling now aborts barriers and rejects broken/timed-out communication; model-hash checks detect rank divergence. The stress test ran 40 alternating all-reduce/broadcast cycles with changing buffer lengths and uneven arrivals across three ranks. A deliberately corrupted replica was rejected by every rank; missing/aborted peers returned errors; an actual failing worker propagated an error and the parent unlinked its shared memory.

## Preservation and limits

The original release-file SHA-256 verification passed. Sequential source, frozen configuration, dataset reference and original tests are unchanged. Actual MNIST data/split hashes matched the released reference. The confirmed training-order bug and the old checker's missing sequential/parameter acceptance checks are corrected; metadata and split-cache handling are also repaired.

Validation covers one macOS/Apple M3 machine. Windows, Linux, other CPU backends, the exact pinned Python runtime and long performance runs were not executed. Passing tests cannot prove absence of every possible race. B3–B5 should rerun correctness checks in their actual measurement environments and recollect Stage 3 timings with the corrected shuffle. No speedup or multi-architecture claim is made.

Included JSON reports and logs are compact evidence. Large per-step tensor snapshots and the MNIST dataset stay in ignored local results/data folders.
