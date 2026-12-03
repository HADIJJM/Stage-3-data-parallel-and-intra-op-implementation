"""Member 6 frozen CPU benchmark. Run in a fresh Python process."""
import os

# These must be set BEFORE importing numerical libraries, including baseline.
THREAD_ENV = {name: "1" for name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")}
THREAD_ENV.update(OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", CUDA_VISIBLE_DEVICES="-1")
os.environ.update(THREAD_ENV)

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import PIL
import psutil
import torch
import torchvision
from torch import nn
from torchvision import datasets

from baseline import SequentialCNN, prepare_mnist, train_one_epoch, evaluate_model

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "benchmark_config.json").read_text(encoding="utf-8"))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_release(root=ROOT):
    manifest = json.loads((root / "release_manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        path = root / name
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"Release file changed or missing: {name}. Extract the original ZIP again.")
    return manifest


def validate_versions(actual, required):
    failures = [f"{key}: installed {actual.get(key)}, required {value}"
                for key, value in required.items()
                if str(actual.get(key, "")).split("+")[0] != value]
    if failures:
        raise RuntimeError("Environment mismatch. Follow README.md setup:\n" + "\n".join(failures))


def configure_runtime():
    if torch.version.cuda is not None or torch.version.hip is not None:
        raise RuntimeError("Install the CPU-only PyTorch build using README.md instructions.")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = True
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("Sequential thread controls were not applied.")


def installed_versions():
    versions = dict(python=platform.python_version(), torch=torch.__version__,
                    torchvision=torchvision.__version__, numpy=np.__version__,
                    psutil=psutil.__version__, pillow=PIL.__version__)
    for name in ("filelock", "fsspec", "jinja2", "markupsafe", "mpmath", "networkx",
                 "sympy", "typing-extensions"):
        versions[name] = importlib.metadata.version(name)
    return versions


def cpu_model_name():
    try:
        if platform.system() == "Windows":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if platform.system() == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if platform.system() == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "unknown - add CPU model to run notes"


def system_info(member, location, notes):
    frequency = psutil.cpu_freq()
    return dict(machine=f"member{member:02d}", member=member, location=location,
                cpu_model=cpu_model_name(), physical_cores=psutil.cpu_count(logical=False),
                logical_cores=psutil.cpu_count(logical=True),
                available_logical_cores=os.cpu_count(),
                reported_cpu_frequency_mhz=frequency._asdict() if frequency else None,
                ram_gib=round(psutil.virtual_memory().total / 1024 ** 3, 2),
                os=platform.platform(), architecture=platform.machine(),
                versions=installed_versions(), device="cpu",
                torch_threads=torch.get_num_threads(),
                torch_interop_threads=torch.get_num_interop_threads(),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                mkldnn_enabled=torch.backends.mkldnn.enabled,
                thread_environment=THREAD_ENV, notes=notes,
                torch_build=torch.__config__.show())


def tensor_hash(*tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(array.shape).encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def dataset_checks(data_dir, config):
    data = prepare_mnist(data_dir=str(data_dir), train_size=1000,
                         batch_size=config["batch_size"], seed=config["seed"])
    full = data.train_loader.dataset.dataset.dataset
    test = data.test_loader.dataset
    train_indices = data.train_loader.dataset.dataset.indices
    val_indices = data.val_loader.dataset.indices
    if len(full) != 60000 or len(test) != 10000 or len(val_indices) != 5000:
        raise RuntimeError("Unexpected MNIST counts.")
    if set(train_indices).intersection(val_indices):
        raise RuntimeError("Training and validation sets overlap.")
    images, labels = next(iter(data.train_loader))
    if (images.shape != (config["batch_size"], 1, 28, 28)
            or images.dtype != torch.float32 or labels.dtype != torch.int64
            or not 0 <= float(images.min()) <= float(images.max()) <= 1
            or not 0 <= int(labels.min()) <= int(labels.max()) <= 9):
        raise RuntimeError("Input shape/type/range checks failed.")
    info = dict(full_train_count=len(full), training_pool_count=len(train_indices),
                validation_count=len(val_indices), test_count=len(test),
                full_train_sha256=tensor_hash(full.data, full.targets),
                test_sha256=tensor_hash(test.data, test.targets),
                train_indices_sha256=tensor_hash(torch.tensor(train_indices, dtype=torch.int64)),
                validation_indices_sha256=tensor_hash(torch.tensor(val_indices, dtype=torch.int64)))
    reference_path = ROOT / "dataset_reference.json"
    if reference_path.exists():
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        if info != reference:
            raise RuntimeError("MNIST data or split differs from the released dataset reference.")
    return info


def validate_trial(row):
    for key in ("train_time_s", "val_time_s", "total_time_s", "cpu_time_s",
                "final_train_loss", "final_val_loss", "final_train_acc", "final_val_acc"):
        value = row[key]
        if not math.isfinite(value) or value < 0:
            raise RuntimeError(f"Invalid trial metric: {key}={value}")
    for key in ("final_train_acc", "final_val_acc"):
        if row[key] > 1:
            raise RuntimeError(f"Invalid accuracy: {key}={row[key]}")
    if row["total_time_s"] <= 0:
        raise RuntimeError("Trial timing must be positive.")


def run_trial(train_size, config, data_dir):
    # Loading, splitting, RNG reset, model/optimizer creation and GC are untimed.
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    data = prepare_mnist(data_dir=str(data_dir), train_size=train_size,
                         batch_size=config["batch_size"], seed=config["seed"])
    model = SequentialCNN().to("cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    criterion = nn.CrossEntropyLoss()
    gc.collect()
    epoch_rows = []
    for epoch in range(1, config["epochs"] + 1):
        wall0, cpu0 = time.perf_counter(), time.process_time()
        train = train_one_epoch(model, data.train_loader, optimizer, criterion)
        wall1 = time.perf_counter()
        val = evaluate_model(model, data.val_loader, criterion)
        wall2, cpu2 = time.perf_counter(), time.process_time()
        # No printing, serialization, profiling or model hashing inside timers.
        epoch_rows.append(dict(epoch=epoch, train_time_s=wall1 - wall0,
                               val_time_s=wall2 - wall1, cpu_time_s=cpu2 - cpu0,
                               train_loss=train["loss"], train_accuracy=train["accuracy"],
                               val_loss=val["loss"], val_accuracy=val["accuracy"]))
    train_time = sum(row["train_time_s"] for row in epoch_rows)
    val_time = sum(row["val_time_s"] for row in epoch_rows)
    row = dict(train_size=data.train_count, epochs=config["epochs"],
               batch_size=config["batch_size"], train_time_s=train_time,
               val_time_s=val_time, total_time_s=train_time + val_time,
               cpu_time_s=sum(row["cpu_time_s"] for row in epoch_rows),
               final_train_acc=train["accuracy"], final_val_acc=val["accuracy"],
               final_train_loss=train["loss"], final_val_loss=val["loss"],
               model_sha256=tensor_hash(*model.state_dict().values()))
    validate_trial(row)
    return row, epoch_rows


def summarize(trial_rows):
    rows = []
    for size in sorted({row["train_size"] for row in trial_rows}):
        trials = [row for row in trial_rows if row["train_size"] == size]
        total = [row["total_time_s"] for row in trials]
        train = [row["train_time_s"] for row in trials]
        std = statistics.stdev(total) if len(total) > 1 else 0.0
        identical = len({tuple(row[key] for key in ("model_sha256", "final_train_acc",
                                                   "final_val_acc", "final_train_loss",
                                                   "final_val_loss")) for row in trials}) == 1
        rows.append(dict(machine=trials[0]["machine"], cpu_model=trials[0]["cpu_model"],
                         logical_cores=trials[0]["logical_cores"], train_size=size,
                         epochs=trials[0]["epochs"], repeats=len(trials),
                         mean_total_s=statistics.mean(total), std_total_s=std,
                         cv_pct=100 * std / statistics.mean(total),
                         min_total_s=min(total), max_total_s=max(total),
                         mean_train_s=statistics.mean(train),
                         mean_val_s=statistics.mean(row["val_time_s"] for row in trials),
                         train_samples_per_s=size * trials[0]["epochs"] / statistics.mean(train),
                         cpu_wall_ratio=statistics.mean(row["cpu_time_s"] / row["total_time_s"]
                                                       for row in trials),
                         val_acc_identical=len({row["final_val_acc"] for row in trials}) == 1,
                         workload_identical=identical))
    return rows


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparison_eligible(mode, location, valid):
    return mode == "full" and location == "local" and valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member", type=int, choices=range(1, 12))
    parser.add_argument("--mode", choices=("full", "smoke"), default="full")
    parser.add_argument("--location", choices=("local", "vm", "cloud"), default="local")
    parser.add_argument("--notes", default="")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--prepare-data", action="store_true")
    actions.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not (args.prepare_data or args.verify_only) and args.member is None:
        parser.error("--member 1 through 11 is required for a benchmark run")
    manifest = verify_release()
    validate_versions(installed_versions(), CONFIG["required_versions"])
    configure_runtime()
    if args.verify_only:
        print(f"PASS: {CONFIG['release']}; release files, pinned versions, CPU thread controls.")
        return
    if args.prepare_data:
        for training in (True, False):
            datasets.MNIST(str(args.data_dir), train=training, download=True)
        print(json.dumps(dataset_checks(args.data_dir, CONFIG), indent=2))
        print("PASS: MNIST prepared and validated; preparation was not benchmarked.")
        return
    info = system_info(args.member, args.location, args.notes)
    data_info = dataset_checks(args.data_dir, CONFIG)
    config = dict(CONFIG)
    if args.mode == "smoke":
        config.update(train_sizes=[1000], epochs=1, repeats=2)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = args.output_dir / f"member{args.member:02d}_{args.mode}_{run_id}"
    directory.mkdir(parents=True, exist_ok=False)
    environment = dict(release=CONFIG["release"], mode=args.mode, run_id=run_id,
                       started_utc=datetime.now(timezone.utc).isoformat(),
                       release_manifest_sha256=sha256_file(ROOT / "release_manifest.json"),
                       release_files=manifest["files"], configuration=config,
                       system=info, dataset=data_info, status="running")
    write_json(directory / "environment.json", environment)
    (directory / "torch_build.txt").write_text(info["torch_build"], encoding="utf-8")
    print(f"{CONFIG['release']} | {args.mode} | member{args.member:02d} | {info['cpu_model']}", flush=True)
    print("Warm-up: 1,000 training images, 5,000 validation images, one epoch (unrecorded).", flush=True)
    run_trial(config["warmup_train_size"], dict(config, epochs=config["warmup_epochs"]), args.data_dir)
    trials, epochs = [], []
    for rep in range(1, config["repeats"] + 1):
        for size in config["train_sizes"]:
            trial, epoch_rows = run_trial(size, config, args.data_dir)
            common = dict(machine=info["machine"], release=CONFIG["release"],
                          mode=args.mode, run_id=run_id, train_size=size, repeat=rep)
            trials.append(dict(common, cpu_model=info["cpu_model"],
                               physical_cores=info["physical_cores"],
                               logical_cores=info["logical_cores"], torch_threads=1,
                               torch_interop_threads=1, **{k: v for k, v in trial.items()
                                                         if k != "train_size"}))
            epochs.extend(dict(common, **row) for row in epoch_rows)
            # Checkpoint raw data after each completed trial, outside the timers.
            write_csv(directory / "trials.csv", trials)
            write_csv(directory / "epochs.csv", epochs)
            print(f"repeat {rep}/{config['repeats']} | N={size:6,d} | total={trial['total_time_s']:.3f}s "
                  f"| val accuracy={trial['final_val_acc']:.2%}", flush=True)
    summary = summarize(trials)
    for row in summary:
        row.update(release=CONFIG["release"], mode=args.mode, run_id=run_id)
    write_csv(directory / "summary.csv", summary)
    identical = all(row["workload_identical"] for row in summary)
    expected_trials = len(config["train_sizes"]) * config["repeats"]
    completed = len(trials) == expected_trials and len(epochs) == expected_trials * config["epochs"]
    issues = []
    if any(row["cv_pct"] > 5 for row in summary):
        issues.append("Total-time CV exceeds 5% for at least one size; retain these data and investigate system load.")
    if any(row["cpu_wall_ratio"] > 1.2 for row in summary):
        issues.append("CPU/wall ratio exceeds 1.2; investigate thread activity before combining results.")
    if not identical:
        issues.append("Model hashes or final metrics differ across repetitions; investigate reproducibility.")
    valid = completed and identical and not any(row["cpu_wall_ratio"] > 1.2 for row in summary)
    checks = dict(completed=completed, expected_trials=expected_trials,
                  recorded_trials=len(trials), recorded_epochs=len(epochs),
                  workload_identical=identical, issues=issues,
                  eligible_for_team_comparison=comparison_eligible(args.mode, args.location, valid))
    write_json(directory / "checks.json", checks)
    environment.update(status="complete" if valid else "needs_review",
                       finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(directory / "environment.json", environment)
    print("\nN       mean total(s)   sample std(s)   CV(%)   mean train(s)   mean val(s)")
    for row in summary:
        print(f"{row['train_size']:6,d}  {row['mean_total_s']:13.3f}  {row['std_total_s']:13.3f} "
              f" {row['cv_pct']:6.2f}  {row['mean_train_s']:13.3f}  {row['mean_val_s']:11.3f}")
    for issue in issues:
        print("REVIEW:", issue)
    print(f"\nResults: {directory}")
    print("Official run complete." if checks["eligible_for_team_comparison"]
          else "Smoke test complete; excluded from official results." if valid and args.mode == "smoke"
          else "VM/cloud diagnostic complete; excluded from required local results." if valid
          else "Run needs review; excluded from official results.")
    if not valid:
        raise RuntimeError("Benchmark validation failed; see checks.json.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
