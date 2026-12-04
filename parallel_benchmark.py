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
    if p < 1:
        raise ValueError("process count must be positive")
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("worker output directory must be empty")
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
    dataset_info = seq.dataset_checks(args.data_dir, config)
    seq.configure_runtime()
    if strategy == "intraop":
        torch.set_num_threads(p)
    info = seq.system_info(args.member, args.location, args.notes)
    cores = info["logical_cores"] or 1
    print(f"\n=== {strategy} p={p} | {info['cpu_model']} | {cores} logical cores ===", flush=True)
    if p > cores:
        print(f"WARNING: p={p} exceeds logical cores ({cores}); result is oversubscribed.", flush=True)
    if strategy == "dataparallel":
        records = run_workers(p, config, directory)
    else:  # intraop: one process, p OpenMP/MKL-DNN threads inside PyTorch operators
        directory.mkdir(parents=True)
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
    expected = len(config["train_sizes"]) * config["repeats"]
    if len(trials) != expected or len(epochs) != expected * config["epochs"]:
        raise RuntimeError("Incomplete parallel results")
    summary = seq.summarize(trials)
    identical = all(row["workload_identical"] for row in summary)
    seq.write_json(directory / "checks.json", dict(completed=True, workload_identical=identical,
                   replica_hashes_checked=strategy == "dataparallel",
                   eligible_for_team_comparison=args.mode == "full" and args.location == "local" and identical))
    for row in summary:
        row.update(strategy=strategy, processes=p, mode=args.mode, run_id=run_id)
    seq.write_csv(directory / "trials.csv", trials)
    seq.write_csv(directory / "epochs.csv", epochs)
    seq.write_csv(directory / "summary.csv", summary)
    seq.write_json(directory / "environment.json",
                   dict(strategy=strategy, processes=p, mode=args.mode, run_id=run_id,
                        status="complete" if identical else "needs_review",
                        worker_intraop_threads=p if strategy == "intraop" else 1,
                        worker_interop_threads=1,
                        source_sha256={name: seq.sha256_file(seq.ROOT / name) for name in
                                       ("parallel_train.py", "parallel_benchmark.py", "baseline.py", "benchmark.py")},
                        dataset=dataset_info,
                        configuration={k: v for k, v in config.items() if k != "required_versions"},
                        system=info))
    print("N       mean total(s)   CV(%)   identical")
    for row in summary:
        print(f"{row['train_size']:6,d}  {row['mean_total_s']:13.3f}  {row['cv_pct']:6.2f}   {row['workload_identical']}")
    print(f"Results: {directory}")
    if not identical:
        raise RuntimeError("Parallel repetitions differ; see checks.json")
    return directory


def correctness_check(args):
    from correctness import check
    return check(args, run_workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--member", type=int, choices=range(1, 12))
    parser.add_argument("--strategy", choices=("dataparallel", "intraop"), default="dataparallel")
    parser.add_argument("--procs", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--mode", choices=("full", "smoke"), default="full")
    parser.add_argument("--location", choices=("local", "vm", "cloud"), default="local")
    parser.add_argument("--notes", default="")
    parser.add_argument("--check", action="store_true", help="correctness test only")
    parser.add_argument("--diagnostic-only", action="store_true",
                        help="allow a different runtime for --check only; never benchmark results")
    parser.add_argument("--synthetic", action="store_true",
                        help="random data, only to test the code without MNIST; never report it")
    parser.add_argument("--data-dir", type=Path, default=seq.ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=seq.ROOT / "results_parallel")
    args = parser.parse_args()
    if args.member is None and not args.check:
        parser.error("--member 1..11 is required (or use --check)")
    if any(p < 1 for p in args.procs) or len(set(args.procs)) != len(args.procs):
        parser.error("--procs must contain unique positive integers")
    if (args.synthetic or args.diagnostic_only) and not args.check:
        parser.error("--synthetic and --diagnostic-only are permitted only with --check")
    seq.verify_release()
    if not args.diagnostic_only:
        seq.validate_versions(seq.installed_versions(), seq.CONFIG["required_versions"])
    seq.configure_runtime()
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
