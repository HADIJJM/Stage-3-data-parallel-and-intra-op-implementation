"""Stage 3 driver: run the Stage 1 protocol with 1, 2, 4, 8 ... processes/threads.

Examples (use the same .venv as Stage 1, inside Member6_Final_Benchmark/):
  python parallel_benchmark.py --check --procs 2 4              # correctness first
  python parallel_benchmark.py --member 6 --mode smoke --procs 1 2
  python parallel_benchmark.py --member 6 --mode full --strategy dataparallel --procs 1 2 4 8
  python parallel_benchmark.py --member 6 --mode full --strategy intraop --procs 1 2 4 8
"""
import benchmark as seq  # sets the 1-thread environment variables BEFORE torch is used

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.multiprocessing as mp

from multiprocessing.shared_memory import SharedMemory

from parallel_train import buffer_width, worker


def make_config(args):
    config = dict(seq.CONFIG)
    if args.mode == "smoke":
        config.update(train_sizes=[1000], epochs=1, repeats=2)
    config.update(data_dir=str(args.data_dir), synthetic=args.synthetic,
                  validation_size=1000 if args.synthetic else config["validation_size"])
    return config


def run_workers(p, config, directory):
    directory.mkdir(parents=True, exist_ok=True)
    wcfg = dict(config, out_dir=str(directory))
    shm = SharedMemory(create=True, size=p * buffer_width() * 8)  # shared all-reduce buffer
    try:
        barrier = mp.get_context("spawn").Barrier(p)
        mp.spawn(worker, args=(p, wcfg, shm.name, barrier), nprocs=p, join=True)
    finally:
        shm.close()
        shm.unlink()
    return json.loads((directory / "raw.json").read_text(encoding="utf-8"))


def run_one(strategy, p, config, args):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = args.output_dir / f"member{args.member:02d}_{strategy}_p{p:02d}_{args.mode}_{run_id}"
    info = seq.system_info(args.member, args.location, args.notes)
    cores = info["logical_cores"] or 1
    print(f"\n=== {strategy} p={p} | {info['cpu_model']} | {cores} logical cores ===", flush=True)
    if p > cores:
        print(f"WARNING: p={p} exceeds logical cores ({cores}); result is oversubscribed.", flush=True)
    if strategy == "dataparallel":
        records = run_workers(p, config, directory)
    else:  # intraop: one process, p OpenMP/MKL-DNN threads inside PyTorch operators
        directory.mkdir(parents=True)
        torch.set_num_threads(p)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.use_deterministic_algorithms(True)
        seq.run_trial(config["warmup_train_size"], dict(config, epochs=config["warmup_epochs"]), args.data_dir)
        records = []
        for rep in range(1, config["repeats"] + 1):
            for size in config["train_sizes"]:
                row, epoch_rows = seq.run_trial(size, config, args.data_dir)
                records.append(dict(repeat=rep, size=size, trial=row, epochs=epoch_rows))
                print(f"  p={p} repeat {rep} N={size:6,d} total={row['total_time_s']:.3f}s", flush=True)
    trials, epochs = [], []
    for rec in records:
        common = dict(machine=info["machine"], release=seq.CONFIG["release"], mode=args.mode,
                      run_id=run_id, strategy=strategy, processes=p,
                      train_size=rec["size"], repeat=rec["repeat"])
        trials.append(dict(common, cpu_model=info["cpu_model"], physical_cores=info["physical_cores"],
                           logical_cores=info["logical_cores"],
                           **{k: v for k, v in rec["trial"].items() if k != "train_size"}))
        epochs.extend(dict(common, **r) for r in rec["epochs"])
    summary = seq.summarize(trials)
    for row in summary:
        row.update(strategy=strategy, processes=p, mode=args.mode, run_id=run_id)
    seq.write_csv(directory / "trials.csv", trials)
    seq.write_csv(directory / "epochs.csv", epochs)
    seq.write_csv(directory / "summary.csv", summary)
    seq.write_json(directory / "environment.json",
                   dict(strategy=strategy, processes=p, mode=args.mode, run_id=run_id,
                        configuration={k: v for k, v in config.items() if k != "required_versions"},
                        system=info))
    print("N       mean total(s)   CV(%)   identical")
    for row in summary:
        print(f"{row['train_size']:6,d}  {row['mean_total_s']:13.3f}  {row['cv_pct']:6.2f}   {row['workload_identical']}")
    print(f"Results: {directory}")
    return directory


def correctness_check(args):
    """Replicas must reproduce the 1-process run (same global batches, summed gradients)."""
    config = dict(make_config(args), train_sizes=[1000], epochs=2, repeats=1,
                  skip_warmup=True, dump_params=True)
    root = args.output_dir / ("check_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    runs = {}
    for p in [1] + [p for p in args.procs if p != 1]:
        directory = root / f"p{p:02d}"
        records = run_workers(p, config, directory)
        runs[p] = (records[0]["trial"], torch.load(directory / "params.pt"))
    ref_trial, ref_params = runs[1]
    ok = True
    for p, (trial, params) in runs.items():
        if p == 1:
            continue
        max_diff = max((params[k] - ref_params[k]).abs().max().item() for k in ref_params)
        d_loss = abs(trial["final_train_loss"] - ref_trial["final_train_loss"])
        d_acc = abs(trial["final_val_acc"] - ref_trial["final_val_acc"])
        passed = d_loss < 1e-3 and d_acc <= 0.005
        ok &= passed
        print(f"p={p} vs p=1: max|dW|={max_diff:.2e}  d(train loss)={d_loss:.2e}  "
              f"d(val acc)={d_acc:.4f}  {'PASS' if passed else 'FAIL'}")
    print("Correctness:", "PASS" if ok else "FAIL (investigate before benchmarking)")
    if not ok:
        raise RuntimeError("Parallel result differs from the 1-process result.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--member", type=int, choices=range(1, 12))
    parser.add_argument("--strategy", choices=("dataparallel", "intraop"), default="dataparallel")
    parser.add_argument("--procs", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--mode", choices=("full", "smoke"), default="full")
    parser.add_argument("--location", choices=("local", "vm", "cloud"), default="local")
    parser.add_argument("--notes", default="")
    parser.add_argument("--check", action="store_true", help="correctness test only")
    parser.add_argument("--synthetic", action="store_true",
                        help="random data, only to test the code without MNIST; never report it")
    parser.add_argument("--data-dir", type=Path, default=seq.ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=seq.ROOT / "results_parallel")
    args = parser.parse_args()
    if args.member is None and not args.check:
        parser.error("--member 1..11 is required (or use --check)")
    seq.verify_release()
    seq.validate_versions(seq.installed_versions(), seq.CONFIG["required_versions"])
    if args.check:
        args.member = args.member or 0
        return correctness_check(args)
    config = make_config(args)
    for p in args.procs:
        run_one(args.strategy, p, config, args)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
