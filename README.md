# Stage 3: CPU data parallelism and intra-op parallelism

B2 correctness checks, fixes, synchronization tests and validation instructions
are documented in [B2_CORRECTNESS.md](B2_CORRECTNESS.md). Observed validation
results are in [validation_b2/REPORT.md](validation_b2/REPORT.md).

B5 speed-up, efficiency, scalability and bottleneck analysis of the B3 (Intel) and
B4 (Apple M4) results is in
[stage3_results/B5_analysis/README_B5_Analysis.md](stage3_results/B5_analysis/README_B5_Analysis.md).

The original Stage 1 baseline/setup guide follows. Some historical handoff files
it names are not included in this repository; the B2 report lists the evidence
actually collected here.

# Stage 1 benchmark — instructions for all 11 members

Release: **stage1-member6-v1.0.0**. Submission deadline: **18 October 2026**.

Every member runs this release on their own computer and sends back one complete
`full` results folder. Member 6 prepared the common code and configuration; each
member supplies their own hardware results. Aim to return results by 16 October
so the group can assemble the report before the deadline.

## Fixed experiment

| Setting | Required value |
|---|---|
| Training sizes, in ascending order | 1,000; 2,500; 5,000; 10,000; 20,000; 40,000 |
| Validation | The same seeded 5,000-image split in every trial |
| Training pool / held-out test set | 55,000 / 10,000 images |
| Epochs / repetitions | 10 / 3 per size |
| Batch size / learning rate | 128 / 0.001 |
| Seeds | 42 for Python, NumPy, PyTorch, split and training shuffle |
| Device | CPU, float32 |
| Execution | One intra-op thread, one inter-op thread; `num_workers=0` |
| Libraries | Single-thread environment settings; MKLDNN enabled |
| Order | Repeat 1 of all six sizes, then repeat 2, then repeat 3 |
| Warm-up | One unrecorded epoch: 1,000 train + 5,000 validation images |
| Model reset | Fresh CNN, Adam state and seeded loaders for every trial |
| Workload | 18 timed trials and 180 epoch rows per member |

The architecture is the team's original CNN: two padded 3×3 convolutions
(1→32→64 channels), ReLU and 2×2 max pooling after each convolution, then
Flatten → Linear(3,136→128) → ReLU → Linear(128→10). Loss is cross entropy;
Adam uses its PyTorch defaults (betas 0.9/0.999, eps 1e-8, weight decay 0).
Images use `ToTensor()` scaling to [0,1]. The first N indices of the seeded
55,000-image training split form each size, so subsets are nested. Training
shuffles each epoch; validation does not. The held-out test set is prepared
but is not evaluated or timed in this benchmark.

## 1. Extract and install

Extract `Member6_Final_Benchmark_v1.0.0.zip`. Open a terminal **inside the
extracted `Member6_Final_Benchmark` folder**. Keep its files unchanged.
The runner verifies SHA-256 fingerprints and rejects edited code/settings.

The standardized environment is Python **3.11.16**, PyTorch **2.8.0**, torchvision
**0.23.0**, NumPy **1.26.4**, psutil **7.0.0** and Pillow **11.3.0**. Supporting
dependencies are also pinned in `requirements.txt` and verified by the runner.
CPU build suffixes such as `+cpu` are recorded; CUDA/ROCm builds are rejected.
The tested platform is Windows x64. Linux/macOS instructions are supplied,
but have not been executed during Member 6's Windows validation.

Install `uv` if needed using the [official uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/).
If you already have Python/pip, an installation option is `python -m pip install uv`.
Open a new terminal if `uv` is not found after installation. uv can install a
[specific Python version](https://docs.astral.sh/uv/guides/install-python/), so
your existing Python installation can remain in place.

**Windows PowerShell:**

```powershell
uv python install 3.11.16
uv venv --python 3.11.16 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt torch==2.8.0+cpu torchvision==0.23.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe benchmark.py --verify-only
.\.venv\Scripts\python.exe benchmark.py --prepare-data
```

**Linux:**

```bash
uv python install 3.11.16
uv venv --python 3.11.16 .venv
uv pip install --python .venv/bin/python -r requirements.txt torch==2.8.0+cpu torchvision==0.23.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
.venv/bin/python benchmark.py --verify-only
.venv/bin/python benchmark.py --prepare-data
```

**macOS:** use the Linux commands, replacing the install line with:

```bash
uv pip install --python .venv/bin/python -r requirements.txt torch==2.8.0 torchvision==0.23.0
```

The platform-specific PyTorch packages follow the
[official version-pair installation instructions](https://pytorch.org/get-started/previous-versions/#v280).
The runner always trains on CPU, including Apple Silicon. Installation and
MNIST download require internet access; the smoke/full benchmarks use local
files only. A CPU package download may be several hundred MB.

`--prepare-data` downloads and checks MNIST once. Data and split fingerprints
must match `dataset_reference.json`; a missing/different dataset stops the run.

## 2. Prepare your computer

Use your own local computer for the required member result. Plug a laptop
into power, choose the same power mode for the whole experiment, and close
heavy applications, games and other training jobs. Finish installations and
updates first. Let the machine become idle, keep it ventilated, and prevent
sleep during the run. Record power mode, plugged-in status and any unavoidable
background load in `--notes`. Keep these conditions constant across all trials.

Use a fresh terminal process for each command. Run the supplied script rather
than timing notebook cells: the script sets library thread controls before
importing PyTorch/NumPy. GPU availability does not change the CPU workload.
Do not edit sizes, epochs, seeds or threads for a slow computer. Keep the full
experiment overnight if necessary; runtime depends on the computer.

## 3. Run the smoke test, then the official benchmark

Replace `6` with **your member number (1–11)**. The example is for Member 6.

**Windows:**

```powershell
.\.venv\Scripts\python.exe benchmark.py --member 6 --mode smoke --notes "Plugged in; balanced power mode; heavy apps closed"
.\.venv\Scripts\python.exe benchmark.py --member 6 --mode full --notes "Plugged in; balanced power mode; heavy apps closed"
```

**Linux/macOS:**

```bash
.venv/bin/python benchmark.py --member 6 --mode smoke --notes "Record actual power mode, power supply and background load"
.venv/bin/python benchmark.py --member 6 --mode full --notes "Record actual power mode, power supply and background load"
```

The smoke test uses 1,000 training images, one epoch and two timed repetitions,
plus the standard warm-up. Its model hashes and metrics must repeat exactly.
It is automatically labeled `smoke` and excluded from official comparisons.
Run `full` only after the smoke test succeeds.

Optional developer contract checks, separate from any benchmark:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

If using a VM/cloud runtime for additional diagnostic work, add
`--location vm` or `--location cloud` and describe the runtime in `--notes`.
Such a result records the allocated machine, not your personal computer;
keep it separate from required local results. CPU/core counts may reflect
the host or allocation. Record VM allocation restrictions in the notes.

## 4. What to send back

The final line prints your result folder, for example:

```text
results/member06_full_<UTC timestamp>/
    environment.json
    torch_build.txt
    trials.csv
    epochs.csv
    summary.csv
    checks.json
```

ZIP **that entire `full` folder** and send it to the group. Do not send the
virtual environment, MNIST dataset, smoke folder or only a screenshot.
Keep all raw repetitions; do not select the fastest run. Every run has a
new timestamp, so rerunning preserves earlier results. If interrupted,
completed trials remain on disk, but the partial folder is not an official
result. Restart the full run in a fresh process; no partial-run merging.

CPU specifications are recorded automatically in `environment.json`:
CPU model, physical cores, logical processors, available logical processors,
RAM, OS/architecture, reported CPU frequency, Python/library versions,
thread counts, backend build and run notes. Physical cores differ from
logical processors when simultaneous multithreading is available. A
frequency snapshot is not a guaranteed frequency during all trials.

If CPU model is `unknown` or physical cores are `null`, add the missing
information in the notes of a new run. On Windows check Task Manager →
Performance → CPU (name, Cores, Logical processors); Linux can use `lscpu`,
and macOS can use System Information or `sysctl -n hw.physicalcpu hw.logicalcpu`.
Record what you observe without assuming logical cores equal physical cores.

## 5. Timing definitions and acceptance

`time.perf_counter()` measures wall-clock durations of each complete training
and validation epoch. `time.process_time()` measures combined process CPU time.
`train_time_s` and `val_time_s` are sums over 10 epochs; `total_time_s` is their
sum. Total excludes setup time and the gaps between epoch timers. It is not
the terminal command's elapsed time. Throughput is N×10 / summed training
time, counting all training examples across all epochs.

Measured work includes synchronous batch fetching, per-image conversion,
collation, forward passes, loss/metrics, backward passes and Adam updates.
Excluded work includes downloading, reading/decompressing the dataset into
memory, constructing the split/loaders/model/optimizer, seeding, initial GC,
warm-up, profiling, printing, model hashing and writing result files.
Batch conversion is intentionally kept as part of the team's original
epoch workload; removing it would change the baseline.

`summary.csv` reports arithmetic means, **sample** standard deviations
(denominator n−1), minimum, maximum, CV=100×std/mean, throughput and CPU/wall
ratio. Identical validation accuracy alone is a weak replay check, so the
runner also compares final model hashes and loss/accuracy values within each
machine across repetitions. Exact hashes need not match between different
CPU architectures or operating systems; PyTorch documents that
[cross-platform reproducibility is not guaranteed](https://docs.pytorch.org/docs/2.8/notes/randomness.html).

Before combining a result, check:

- `environment.json` status is `complete`, mode is `full`, location is `local`.
- `checks.json` says `eligible_for_team_comparison: true`.
- There are 18 trial rows, 180 epoch rows and six summary rows.
- Release fingerprints, full configuration and dataset/split hashes match.
- CPU/software metadata and notes are present. Group comparisons by OS/backend
  as appropriate: matching package versions cannot make all platform binaries
  identical, so cross-machine timings reflect hardware plus platform effects.

CV above 5% is flagged for review; investigate background load, heat or power
changes and preserve the original results. This threshold is a team quality
screen, not a statistical proof of validity. Differing replay hashes/metrics
or CPU/wall ratio above 1.2 make the run ineligible pending investigation.
CPU/wall ratio is a diagnostic, not proof of a particular core/thread count.
Do not discard individual slow trials to improve a reported mean.

## Troubleshooting

- **Environment mismatch:** use the `.venv` interpreter shown above and reinstall
  the exact pinned packages. Do not update packages midway through collection.
- **Changed/missing release file:** extract the original ZIP again. A code
  correction requires a new group release and rerunning affected comparisons.
- **Missing MNIST:** rerun `--prepare-data` before benchmarking. To use a shared
  dataset directory, supply the same `--data-dir PATH` to preparation and runs.
- **Replay or thread-control failure:** run the script in a fresh process with
  the official CPU packages, then inspect `checks.json` and metadata.
- **Download/install unavailable on your platform:** send the exact error and
  OS/architecture to Member 6; keep a different environment in a separate
  diagnostic cohort until the group agrees on a replacement release.

## Package contents and handoff

`baseline.py` contains Members 1–2's workload recovered from the Member 5
notebook; `benchmark.py` standardizes Member 3's timing approach.
`benchmark_config.json`, `requirements.txt`, `.python-version`,
`dataset_reference.json` and `release_manifest.json` freeze the experiment.
`tests/` contains contract checks. `MEMBER6_SETUP_REPORT.md` explains decisions
and provenance. `VALIDATION_REPORT.md` and `validation/` record the local
release tests. `GROUP_MESSAGE.txt` is a ready-to-send note for the group.

Members 4–5's original profiling/scalability results remain preliminary,
separate evidence. They used earlier configurations/environments; do not
append them to this release's standardized cross-machine results. Member 5's
nearly linear sequential scaling motivates the size selection, but does not
establish parallel speedup. Keep this CPU baseline for later same-machine
sequential-versus-parallel comparison, where speedup will be measured.

Member 6's completed official-protocol result is already included in `validation/member06_full/`. The group can collect that folder as the Member 6 result and keep the accompanying run-condition notes. The other ten members still run their own local experiments.
