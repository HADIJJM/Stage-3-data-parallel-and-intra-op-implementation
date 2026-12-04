"""B2 checks against the unchanged sequential training functions.

Step snapshots are diagnostic artifacts, never benchmark measurements.
"""
import random
from datetime import datetime, timezone

import benchmark as seq  # apply thread environment before numerical imports
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from baseline import SequentialCNN, train_one_epoch, evaluate_model
from parallel_train import make_datasets

# Float32 summation order changes across batch shards and CPU kernels.
# Limits are recorded in every report. Step limits apply from identical states;
# independent training trajectories are compared through epoch losses/accuracy.
TOLERANCES = {
    "gradients": {"atol": 1e-5, "rtol": 1e-3},
    "parameters": {"atol": 1e-4, "rtol": 1e-3},
    "loss": {"atol": 1e-4, "rtol": 1e-3},
    "accuracy_atol": 0.005,
}


class RecordingDataset(Dataset):
    def __init__(self, dataset):
        self.dataset, self.seen = dataset, []

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        self.seen.append(index)
        return self.dataset[index]


def reference_run(cfg, threads=1):
    """Run the actual baseline training/evaluation functions and capture Adam steps."""
    seq.configure_runtime()
    torch.set_num_threads(threads)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    train, val = make_datasets(cfg["train_sizes"][0], cfg)
    train = RecordingDataset(train)
    loader = DataLoader(train, batch_size=cfg["batch_size"], shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(cfg["seed"]))
    val_loader = DataLoader(val, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
    model = SequentialCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    criterion = nn.CrossEntropyLoss()
    audit, epochs = [], []
    original_step = optimizer.step

    def recorded_step(*args, **kwargs):
        initial = torch.cat([p.detach().reshape(-1) for p in model.parameters()]).clone()
        gradients = torch.cat([p.grad.reshape(-1) for p in model.parameters()]).detach().clone()
        result = original_step(*args, **kwargs)
        audit.append(dict(indices=list(train.seen), initial_parameters=initial, gradients=gradients,
                          parameters=torch.cat([p.detach().reshape(-1) for p in model.parameters()]).clone()))
        train.seen.clear()
        return result

    optimizer.step = recorded_step
    for epoch in range(1, cfg["epochs"] + 1):
        tr = train_one_epoch(model, loader, optimizer, criterion)
        va = evaluate_model(model, val_loader, criterion)
        epochs.append(dict(epoch=epoch, train_loss=tr["loss"], train_accuracy=tr["accuracy"],
                           val_loss=va["loss"], val_accuracy=va["accuracy"]))
    return audit, epochs


def compare(reference, actual, ref_epochs, epochs):
    """Fail on order, finite values, gradients, parameters or any epoch's metrics."""
    failures = []
    maxima = dict(gradients=0.0, parameters=0.0)
    trajectory_difference = 0.0
    if len(reference) != len(actual):
        failures.append("optimizer step count differs")
    for step, (expected, observed) in enumerate(zip(reference, actual), 1):
        if expected["indices"] != observed["indices"]:
            failures.append(f"step {step}: batch indices differ")
        if step == 1 and "initial_parameters" in expected:
            if not torch.equal(expected["initial_parameters"], observed.get("initial_parameters")):
                failures.append("initial model weights differ")
        if expected["parameters"].shape == observed["parameters"].shape:
            trajectory_difference = max(trajectory_difference,
                                        (expected["parameters"] - observed["parameters"]).abs().max().item())
        for key in ("gradients", "parameters"):
            a, b = observed.get("reference_" + key, expected[key]), observed[key]
            if a.shape != b.shape:
                failures.append(f"step {step}: {key} shape differs")
                continue
            if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                failures.append(f"step {step}: nonfinite {key}")
                continue
            maxima[key] = max(maxima[key], (a - b).abs().max().item())
            if not torch.allclose(a, b, **TOLERANCES[key]):
                failures.append(f"step {step}: {key} exceed tolerance")
    if len(ref_epochs) != len(epochs):
        failures.append("epoch count differs")
    for i, (expected, observed) in enumerate(zip(ref_epochs, epochs), 1):
        for key in ("train_loss", "val_loss", "train_accuracy", "val_accuracy"):
            a, b = float(expected[key]), float(observed[key])
            limit = (TOLERANCES["accuracy_atol"] if "accuracy" in key else
                     TOLERANCES["loss"]["atol"] + TOLERANCES["loss"]["rtol"] * abs(a))
            if not (np.isfinite(a) and np.isfinite(b)) or abs(a - b) > limit:
                failures.append(f"epoch {i}: {key} exceeds tolerance")
    return dict(passed=not failures, steps_checked=len(actual), max_abs_difference=maxima,
                trajectory_max_abs_parameter_difference=trajectory_difference, failures=failures)


def check(args, run_workers):
    cfg = dict(seq.CONFIG, data_dir=str(args.data_dir), synthetic=args.synthetic,
               train_sizes=[1000], epochs=2, repeats=1, skip_warmup=True,
               dump_params=True, audit_steps=True, barrier_timeout_s=60)
    if args.synthetic:
        cfg["validation_size"] = 101
    root = args.output_dir / ("check_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    root.mkdir(parents=True)
    report = dict(status="running", diagnostic_only=args.diagnostic_only,
                  synthetic=args.synthetic, performance_results=False,
                  tolerances=TOLERANCES, configuration=cfg,
                  source_sha256={name: seq.sha256_file(seq.ROOT / name) for name in
                                 ("correctness.py", "parallel_train.py", "parallel_benchmark.py", "baseline.py", "benchmark.py")},
                  system=seq.system_info(args.member or 0, args.location, args.notes),
                  comparisons=[])
    if not args.synthetic:
        report["dataset"] = seq.dataset_checks(args.data_dir, cfg)
    seq.write_json(root / "correctness.json", report)
    try:
        reference, ref_epochs = reference_run(cfg)
        for p in dict.fromkeys([1] + args.procs):
            if args.strategy == "dataparallel":
                directory = root / f"p{p:02d}"
                records = run_workers(p, cfg, directory)
                audit = torch.load(directory / "audit.pt", weights_only=True)
                epochs = records[0]["epochs"]
            else:
                audit, epochs = reference_run(cfg, threads=p)
            result = dict(strategy=args.strategy, workers=p,
                          **compare(reference, audit, ref_epochs, epochs))
            report["comparisons"].append(result)
            print(f"{args.strategy} p={p}: {'PASS' if result['passed'] else 'FAIL'} "
                  f"{result['max_abs_difference']}", flush=True)
        report["status"] = "passed" if all(r["passed"] for r in report["comparisons"]) else "failed"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        seq.write_json(root / "correctness.json", report)
        print(f"Correctness report: {root / 'correctness.json'}", flush=True)
    if report["status"] != "passed":
        raise RuntimeError("Sequential/parallel correctness failed; see correctness.json")
