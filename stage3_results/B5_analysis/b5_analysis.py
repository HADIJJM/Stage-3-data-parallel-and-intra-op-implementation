"""B5: speed-up, efficiency, scalability and bottleneck analysis of the Stage 3 runs.

Reads the raw per-run folders collected by B3 (Intel i5-12400F) and B4 (Apple M4),
validates them, and writes CSV tables, Markdown tables and PNG figures.

    python stage3_results/B5_analysis/b5_analysis.py

Needs only Python 3.9+, NumPy and matplotlib (no PyTorch, no MNIST). Nothing is
re-benchmarked: every number is recomputed from the recorded trials.csv files.

Sequential baseline
-------------------
T_seq(N) on each machine is the mean total time of the `intraop` run with p=1.
That run calls the unchanged Stage 1 `benchmark.run_trial` with one intra-op
thread (see parallel_benchmark.run_one), on the same machine and in the same
session as the parallel runs. Speed-ups are also reported against each
strategy's own p=1 run.
"""
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
REPO = RESULTS.parent
TABLES = HERE / "tables"
FIGURES = HERE / "figures"

MACHINES = [
    dict(key="intel", label="Intel i5-12400F", member="B3",
         package=RESULTS / "member03_intel_i5-12400F" / "B3_Intel_Package"),
    dict(key="m4", label="Apple M4", member="B4",
         package=RESULTS / "member04_apple_M4" / "B4_AppleM4_Package"),
]
STRATEGIES = ("dataparallel", "intraop")
STRATEGY_LABEL = {"dataparallel": "Data-parallel (processes)", "intraop": "Intra-op (threads)"}
STRATEGY_SHORT = {"dataparallel": "Data-parallel", "intraop": "Intra-op"}
CV_LIMIT_PCT = 5.0
EXPECTED_TRIALS, EXPECTED_EPOCHS, EXPECTED_SUMMARY = 18, 180, 6
SOURCE_FILES = ("parallel_train.py", "parallel_benchmark.py", "baseline.py", "benchmark.py")

# CNN parameters (README architecture): conv 1->32, conv 32->64 (3x3), FC 3136->128, FC 128->10.
N_PARAMS = (32 * 1 * 9 + 32) + (64 * 32 * 9 + 64) + (3136 * 128 + 128) + (128 * 10 + 10)
ALLREDUCE_BYTES = N_PARAMS * 8  # float64 row per rank in the shared buffer

# ---------------------------------------------------------------- palette --
# Reference light palette (validated: categorical adjacent CVD dE >= 9.1;
# ordinal blue ramps pass monotone-lightness and step-gap checks).
INK, INK_2, INK_3 = "#0b0b0b", "#52514e", "#8a8985"
GRID, SURFACE = "#e4e3df", "#ffffff"
MACHINE_COLOR = {"intel": "#2a78d6", "m4": "#eb6834"}
STRATEGY_STYLE = {"dataparallel": dict(linestyle="-", marker="o"),
                  "intraop": dict(linestyle="--", marker="s")}
SIZES_PLOTTED = (1000, 5000, 20000, 40000)
SIZE_COLOR = dict(zip(SIZES_PLOTTED, ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")))
SIZE_MARKER = dict(zip(SIZES_PLOTTED, ("o", "s", "^", "D")))
P_PLOTTED = (2, 4, 6, 8, 12)
P_COLOR = dict(zip(P_PLOTTED, ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281")))
P_MARKER = dict(zip(P_PLOTTED, ("o", "s", "^", "D", "v")))
SEGMENT_COLOR = {"train": "#2a78d6", "comm": "#eb6834", "val": "#1baf7a"}


# ------------------------------------------------------------------ input --
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_runs(machine):
    """Return {(strategy, p): run dict} for one machine's full runs."""
    runs = {}
    pattern = re.compile(r"member\d+_(dataparallel|intraop)_p(\d+)_full_")
    for folder in sorted((machine["package"] / "raw_results_parallel").iterdir()):
        match = pattern.match(folder.name)
        if not match:
            continue
        strategy, p = match.group(1), int(match.group(2))
        key = (strategy, p)
        if key in runs:
            raise RuntimeError(f"Duplicate run for {machine['key']} {key}: {folder}")
        trials = read_csv(folder / "trials.csv")
        for row in trials:
            for name in ("train_size", "repeat", "processes"):
                row[name] = int(row[name])
            for name in ("train_time_s", "val_time_s", "total_time_s", "cpu_time_s", "comm_time_s"):
                row[name] = float(row[name]) if row.get(name) not in (None, "") else None
        runs[key] = dict(folder=folder, strategy=strategy, p=p, trials=trials,
                         epochs=read_csv(folder / "epochs.csv"),
                         summary=read_csv(folder / "summary.csv"),
                         checks=read_json(folder / "checks.json"),
                         env=read_json(folder / "environment.json"))
    return runs


def load_correctness(machine):
    out = []
    for path in sorted((machine["package"] / "raw_results_parallel" / "correctness_checks").glob("*/correctness.json")):
        data = read_json(path)
        for comp in data["comparisons"]:
            failures = comp["failures"]
            out.append(dict(machine=machine["label"], check=path.parent.name, strategy=comp["strategy"],
                            workers=comp["workers"], passed=comp["passed"],
                            steps_checked=comp["steps_checked"],
                            max_grad_diff=comp["max_abs_difference"]["gradients"],
                            max_param_diff=comp["max_abs_difference"]["parameters"],
                            trajectory_param_diff=comp.get("trajectory_max_abs_parameter_difference"),
                            step_failures=sum(f.startswith("step") for f in failures),
                            epoch_failures=sum(f.startswith("epoch") for f in failures),
                            other_failures=sum(not f.startswith(("step", "epoch")) for f in failures),
                            first_failure=failures[0] if failures else ""))
    return out


# ------------------------------------------------------------- validation --
def validate(machine, runs):
    """One row per run with every acceptance check; also returns a list of problems."""
    config = read_json(REPO / "benchmark_config.json")
    dataset_ref = read_json(REPO / "dataset_reference.json")
    repo_sources = {name: sha256_file(REPO / name) for name in SOURCE_FILES}
    rows, problems = [], []
    for (strategy, p), run in sorted(runs.items()):
        env, checks, trials = run["env"], run["checks"], run["trials"]
        cfg = env["configuration"]
        recomputed = defaultdict(list)
        for t in trials:
            recomputed[t["train_size"]].append(t["total_time_s"])
        summary_match = all(
            math.isclose(float(s["mean_total_s"]), statistics.mean(recomputed[int(s["train_size"])]), rel_tol=1e-9)
            for s in run["summary"])
        complete_grid = all(len(recomputed[n]) == config["repeats"] for n in config["train_sizes"])
        row = dict(
            machine=machine["label"], strategy=strategy, processes=p, run=run["folder"].name,
            completed=checks.get("completed") is True,
            workload_identical=checks.get("workload_identical") is True,
            eligible=checks.get("eligible_for_team_comparison") is True,
            status_complete=env.get("status") == "complete",
            mode_full=env.get("mode") == "full",
            location_local=env["system"].get("location") == "local",
            trial_rows=len(trials), epoch_rows=len(run["epochs"]), summary_rows=len(run["summary"]),
            counts_ok=(len(trials), len(run["epochs"]), len(run["summary"]))
            == (EXPECTED_TRIALS, EXPECTED_EPOCHS, EXPECTED_SUMMARY) and complete_grid,
            summary_matches_trials=summary_match,
            config_matches_stage1=all(cfg[k] == config[k] for k in
                                      ("train_sizes", "validation_size", "epochs", "repeats", "batch_size",
                                       "learning_rate", "seed", "warmup_train_size", "warmup_epochs")),
            dataset_matches_reference=env["dataset"] == dataset_ref,
            threads_ok=env.get("worker_intraop_threads") == (p if strategy == "intraop" else 1),
            sources_match_repo=env["source_sha256"] == repo_sources,
        )
        row["all_ok"] = all(v for k, v in row.items() if isinstance(v, bool))
        if not row["all_ok"]:
            problems.append(f"{machine['label']} {strategy} p={p}: "
                            + ", ".join(k for k, v in row.items() if v is False))
        rows.append(row)
    return rows, problems


# ---------------------------------------------------------------- metrics --
def mean(values):
    return statistics.mean(values)


def describe(trials):
    totals = [t["total_time_s"] for t in trials]
    m = mean(totals)
    sd = statistics.stdev(totals) if len(totals) > 1 else 0.0
    comm = [t["comm_time_s"] for t in trials if t["comm_time_s"] is not None]
    return dict(n=len(totals), mean_total_s=m, std_total_s=sd, cv_pct=100 * sd / m,
                min_total_s=min(totals), max_total_s=max(totals),
                mean_train_s=mean(t["train_time_s"] for t in trials),
                mean_val_s=mean(t["val_time_s"] for t in trials),
                mean_comm_s=mean(comm) if comm else 0.0,
                mean_cpu_s=mean(t["cpu_time_s"] for t in trials),
                cpu_wall_ratio=mean(t["cpu_time_s"] / t["total_time_s"] for t in trials),
                final_val_acc=mean(float(t["final_val_acc"]) for t in trials))


def karp_flatt(speedup, p):
    return (1 / speedup - 1 / p) / (1 - 1 / p) if p > 1 else None


def build_metrics(machine, runs):
    stats = {(s, p, n): describe([t for t in run["trials"] if t["train_size"] == n])
             for (s, p), run in runs.items()
             for n in sorted({t["train_size"] for t in run["trials"]})}
    env = runs[("intraop", 1)]["env"]["system"]
    rows = []
    for (strategy, p, n), d in sorted(stats.items()):
        seq = stats[("intraop", 1, n)]
        own = stats[(strategy, 1, n)]
        s_seq = seq["mean_total_s"] / d["mean_total_s"]
        s_own = own["mean_total_s"] / d["mean_total_s"]
        # Relative SD of a ratio of two independent means (first-order propagation).
        rel_sd = math.hypot(seq["cv_pct"], d["cv_pct"]) / 100 if (strategy, p) != ("intraop", 1) else 0.0
        steps = 10 * math.ceil(n / 128)
        kf = karp_flatt(s_seq, p)
        rows.append(dict(
            machine=machine["label"], machine_key=machine["key"], cpu_model=env["cpu_model"],
            physical_cores=env["physical_cores"], logical_cores=env["logical_cores"],
            strategy=strategy, processes=p, train_size=n, repeats=d["n"],
            mean_total_s=d["mean_total_s"], std_total_s=d["std_total_s"], cv_pct=d["cv_pct"],
            min_total_s=d["min_total_s"], max_total_s=d["max_total_s"],
            mean_train_s=d["mean_train_s"], mean_val_s=d["mean_val_s"], mean_comm_s=d["mean_comm_s"],
            seq_total_s=seq["mean_total_s"],
            speedup_vs_seq=s_seq, speedup_vs_seq_sd=s_seq * rel_sd,
            efficiency_vs_seq=s_seq / p,
            speedup_vs_own_p1=s_own, efficiency_vs_own_p1=s_own / p,
            karp_flatt_e=kf,
            train_phase_speedup=seq["mean_train_s"] / d["mean_train_s"],
            val_phase_speedup=seq["mean_val_s"] / d["mean_val_s"],
            train_share=d["mean_train_s"] / d["mean_total_s"],
            val_share=d["mean_val_s"] / d["mean_total_s"],
            comm_share=d["mean_comm_s"] / d["mean_total_s"],
            comm_ms_per_step=1000 * d["mean_comm_s"] / steps if strategy == "dataparallel" and p > 1 else None,
            # Every rank writes its row and then sums all p rows itself: p*(p+1) rows move per step.
            allreduce_mb_per_step=p * (p + 1) * ALLREDUCE_BYTES / 1e6 if strategy == "dataparallel" and p > 1 else None,
            allreduce_gb_per_s=(p * (p + 1) * ALLREDUCE_BYTES / 1e9) / (d["mean_comm_s"] / steps)
            if strategy == "dataparallel" and p > 1 else None,
            cpu_seconds_vs_seq=d["mean_cpu_s"] / seq["mean_cpu_s"],
            cpu_wall_ratio=d["cpu_wall_ratio"], core_utilisation=d["cpu_wall_ratio"] / p,
            oversubscribed=p > env["logical_cores"], beyond_physical=p > env["physical_cores"],
            final_val_acc=d["final_val_acc"]))
    return rows


def amdahl_fit(rows):
    """Least-squares serial fraction f on 1/S = 1/p + f(1 - 1/p), p <= physical cores."""
    out = []
    groups = defaultdict(list)
    for r in rows:
        groups[(r["machine"], r["strategy"], r["train_size"])].append(r)
    for (machine, strategy, n), group in sorted(groups.items()):
        cores = group[0]["physical_cores"]
        pts = [(r["processes"], r["speedup_vs_seq"]) for r in group if 1 < r["processes"] <= cores]
        x = np.array([1 - 1 / p for p, _ in pts])
        y = np.array([1 / s - 1 / p for p, s in pts])
        f = float(np.clip((x @ y) / (x @ x), 0, 1))
        predicted = [1 / (f + (1 - f) / p) for p, _ in pts]
        rmse = math.sqrt(statistics.mean((a - s) ** 2 for a, (_, s) in zip(predicted, pts)))
        out.append(dict(machine=machine, strategy=strategy, train_size=n,
                        fit_processes=" ".join(str(p) for p, _ in pts), serial_fraction_f=f,
                        amdahl_ceiling=1 / f if f > 0 else float("inf"), fit_rmse_speedup=rmse))
    return out


def size_model(rows):
    """Per (machine, strategy, p): total(N) = a + b*N, i.e. fixed cost + per-sample cost."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["machine"], r["strategy"], r["processes"])].append(r)
    fits = {}
    for key, group in groups.items():
        group.sort(key=lambda r: r["train_size"])
        n = np.array([r["train_size"] for r in group], dtype=float)
        fit = {}
        for name, column in (("total", "mean_total_s"), ("train", "mean_train_s")):
            y = np.array([r[column] for r in group])
            b, a = np.polyfit(n, y, 1)
            residual = y - (a + b * n)
            fit[name] = (a, b, 1 - (residual @ residual) / ((y - y.mean()) @ (y - y.mean())))
        fit["val"] = mean(r["mean_val_s"] for r in group)
        fits[key] = fit
    out = []
    for (machine, strategy, p), fit in sorted(fits.items()):
        seq = fits[(machine, "intraop", 1)]
        a, b, r2 = fit["total"]
        out.append(dict(machine=machine, strategy=strategy, processes=p,
                        fixed_cost_s=a, per_1000_samples_s=1000 * b, r2_total=r2,
                        train_fixed_s=fit["train"][0], train_per_1000_samples_s=1000 * fit["train"][1],
                        mean_val_s=fit["val"],
                        per_sample_speedup=seq["total"][1] / b,
                        fixed_cost_speedup=seq["total"][0] / a))
    return out


def best_configs(rows):
    out = []
    groups = defaultdict(list)
    for r in rows:
        groups[(r["machine"], r["strategy"], r["train_size"])].append(r)
    for (machine, strategy, n), group in sorted(groups.items()):
        best = min(group, key=lambda r: r["mean_total_s"])
        out.append(dict(machine=machine, strategy=strategy, train_size=n, best_processes=best["processes"],
                        best_time_s=best["mean_total_s"], seq_time_s=best["seq_total_s"],
                        speedup_vs_seq=best["speedup_vs_seq"], efficiency_vs_seq=best["efficiency_vs_seq"],
                        time_saved_pct=100 * (1 - best["mean_total_s"] / best["seq_total_s"])))
    return out


# ----------------------------------------------------------------- output --
def fmt(value, digits=3):
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if math.isinf(value):
            return "inf"
        return f"{value:.{digits}g}" if abs(value) < 1e-3 and value != 0 else f"{value:.{digits}f}"
    return str(value)


def write_csv(path, rows, digits=6):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(v, digits) for k, v in row.items()})


def md_table(header, body):
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---:" if i else "---" for i in range(len(header))) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(lines)


def wide(rows, machine, strategy, column, digits):
    sizes = sorted({r["train_size"] for r in rows})
    procs = sorted({r["processes"] for r in rows})
    lookup = {(r["train_size"], r["processes"]): r[column] for r in rows
              if r["machine"] == machine and r["strategy"] == strategy}
    header = ["N"] + [f"p={p}" for p in procs]
    body = [[f"{n:,}"] + [f"{lookup[(n, p)]:.{digits}f}" for p in procs] for n in sizes]
    return header, body


# ---------------------------------------------------------------- figures --
def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "axes.edgecolor": INK_3, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 7.5, "lines.linewidth": 1.6, "lines.markersize": 4.5,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    })


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def select(rows, **conditions):
    return [r for r in rows if all(r[k] == v for k, v in conditions.items())]


def series(rows, x, y):
    rows = sorted(rows, key=lambda r: r[x])
    return [r[x] for r in rows], [r[y] for r in rows]


def core_marker(ax, machine_rows):
    cores = machine_rows[0]["physical_cores"]
    ax.axvline(cores, color=INK_3, linestyle=":", linewidth=1)
    ax.annotate(f"{cores} physical cores", (cores, 1), xycoords=("data", "axes fraction"),
                xytext=(-3, -10), textcoords="offset points", fontsize=7, color=INK_2, ha="right")


def grid_by_size(rows, column, ylabel, title, name, ideal=None, log_y=False):
    procs = sorted({r["processes"] for r in rows})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True)
    for i, machine in enumerate(MACHINES):
        for j, strategy in enumerate(STRATEGIES):
            ax = axes[i][j]
            sub = select(rows, machine=machine["label"], strategy=strategy)
            if ideal == "linear":
                ax.plot(procs, procs, color=INK_3, linestyle="--", linewidth=1, label="Ideal (S = p)")
            elif ideal == "one":
                ax.axhline(1, color=INK_3, linestyle="--", linewidth=1, label="Ideal (E = 1)")
            for n in SIZES_PLOTTED:
                xs, ys = series(select(sub, train_size=n), "processes", column)
                ax.plot(xs, ys, color=SIZE_COLOR[n], marker=SIZE_MARKER[n], label=f"N = {n:,}")
            core_marker(ax, sub)
            if log_y:
                ax.set_yscale("log")
            ax.set_title(f"{machine['label']} - {STRATEGY_LABEL[strategy]}")
            ax.set_xticks(procs)
            if ideal == "linear":
                top = max(r[column] for r in select(rows, machine=machine["label"]))
                ax.set_ylim(0, max(3.0, top * 1.25))
            if i == 1:
                ax.set_xlabel("Processes / threads (p)")
            if j == 0:
                ax.set_ylabel(ylabel)
    if ideal is None and not log_y:
        pass
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(title, fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, name)


def fig_scalability(rows):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True)
    sizes = sorted({r["train_size"] for r in rows})
    for i, machine in enumerate(MACHINES):
        for j, strategy in enumerate(STRATEGIES):
            ax = axes[i][j]
            ax.axhline(1, color=INK_3, linestyle="--", linewidth=1, label="Sequential (S = 1)")
            for p in P_PLOTTED:
                xs, ys = series(select(rows, machine=machine["label"], strategy=strategy, processes=p),
                                "train_size", "speedup_vs_seq")
                ax.plot(xs, ys, color=P_COLOR[p], marker=P_MARKER[p], label=f"p = {p}")
            ax.set_xscale("log")
            ax.set_xticks(sizes)
            ax.set_xticklabels([f"{n / 1000:g}k" for n in sizes])
            ax.minorticks_off()
            ax.set_ylim(0, None)
            ax.set_title(f"{machine['label']} - {STRATEGY_LABEL[strategy]}")
            if i == 1:
                ax.set_xlabel("Training-set size N (images, log scale)")
            if j == 0:
                ax.set_ylabel("Speed-up vs sequential")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Scalability across input size: speed-up vs N at fixed p", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, "b5_fig04_scalability_vs_N.png")


def fig_cross_arch(rows):
    procs = sorted({r["processes"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for ax, n in zip(axes, (1000, 40000)):
        ax.plot(procs, procs, color=INK_3, linestyle="--", linewidth=1, label="Ideal (S = p)")
        for machine in MACHINES:
            for strategy in STRATEGIES:
                xs, ys = series(select(rows, machine=machine["label"], strategy=strategy, train_size=n),
                                "processes", "speedup_vs_seq")
                ax.plot(xs, ys, color=MACHINE_COLOR[machine["key"]], **STRATEGY_STYLE[strategy],
                        label=f"{machine['label']} - {STRATEGY_LABEL[strategy]}")
        ax.set_ylim(0, 4)
        ax.set_xticks(procs)
        ax.set_xlabel("Processes / threads (p)")
        ax.set_title(f"N = {n:,} training images")
    axes[0].set_ylabel("Speed-up vs sequential")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Cross-architecture comparison (each machine vs its own sequential baseline)", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    save(fig, "b5_fig05_cross_architecture_speedup.png")


def fig_breakdown(rows, n=40000):
    procs = sorted({r["processes"] for r in rows})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True)
    width = 0.7
    for i, machine in enumerate(MACHINES):
        seq = select(rows, machine=machine["label"], strategy="intraop", processes=1, train_size=n)[0]
        for j, strategy in enumerate(STRATEGIES):
            ax = axes[i][j]
            sub = sorted(select(rows, machine=machine["label"], strategy=strategy, train_size=n),
                         key=lambda r: r["processes"])
            x = np.arange(len(sub))
            train = np.array([r["mean_train_s"] - r["mean_comm_s"] for r in sub])
            comm = np.array([r["mean_comm_s"] for r in sub])
            val = np.array([r["mean_val_s"] for r in sub])
            edge = dict(edgecolor=SURFACE, linewidth=1)
            ax.bar(x, train, width, color=SEGMENT_COLOR["train"], label="Training (compute + data loading)", **edge)
            ax.bar(x, comm, width, bottom=train, color=SEGMENT_COLOR["comm"],
                   label="All-reduce + barrier wait (incl. per-epoch validation sync)", **edge)
            ax.bar(x, val, width, bottom=train + comm, color=SEGMENT_COLOR["val"], label="Validation", **edge)
            ax.axhline(seq["mean_total_s"], color=INK_3, linestyle="--", linewidth=1, label="Sequential total")
            for xi, r in zip(x, sub):
                ax.annotate(f"{r['mean_total_s']:.0f}s", (xi, r["mean_total_s"]), xytext=(0, 2),
                            textcoords="offset points", ha="center", fontsize=6.5, color=INK_2)
            ax.set_xticks(x)
            ax.set_xticklabels([str(p) for p in procs])
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{machine['label']} - {STRATEGY_LABEL[strategy]}")
            if i == 1:
                ax.set_xlabel("Processes / threads (p)")
            if j == 0:
                ax.set_ylabel(f"Mean time per trial (s), N = {n:,}")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(f"Where the time goes at N = {n:,} (10 epochs, mean of 3 repeats)", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, "b5_fig06_time_breakdown_N40000.png")


def fig_karp_flatt(rows):
    procs = [p for p in sorted({r["processes"] for r in rows}) if p > 1]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for ax, machine in zip(axes, MACHINES):
        for strategy in STRATEGIES:
            for n in (1000, 40000):
                sub = [r for r in select(rows, machine=machine["label"], strategy=strategy, train_size=n)
                       if r["processes"] > 1]
                xs, ys = series(sub, "processes", "karp_flatt_e")
                ax.plot(xs, ys, color=SIZE_COLOR[n], **STRATEGY_STYLE[strategy],
                        label=f"{STRATEGY_LABEL[strategy]}, N = {n:,}")
        core_marker(ax, select(rows, machine=machine["label"]))
        ax.set_xticks(procs)
        ax.set_ylim(0, None)
        ax.set_xlabel("Processes / threads (p)")
        ax.set_title(machine["label"])
    axes[0].set_ylabel("Karp-Flatt serial fraction e")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Experimentally determined serial fraction (rising e = growing parallel overhead)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    save(fig, "b5_fig07_karp_flatt.png")


def fig_phase(rows, n=40000):
    procs = sorted({r["processes"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for ax, machine in zip(axes, MACHINES):
        ax.plot(procs, procs, color=INK_3, linestyle="--", linewidth=1, label="Ideal (S = p)")
        for strategy in STRATEGIES:
            sub = select(rows, machine=machine["label"], strategy=strategy, train_size=n)
            for phase, color in (("train_phase_speedup", SEGMENT_COLOR["train"]),
                                 ("val_phase_speedup", SEGMENT_COLOR["val"])):
                xs, ys = series(sub, "processes", phase)
                label = "training" if phase.startswith("train") else "validation"
                ax.plot(xs, ys, color=color, **STRATEGY_STYLE[strategy],
                        label=f"{STRATEGY_SHORT[strategy]} - {label} phase")
        core_marker(ax, select(rows, machine=machine["label"]))
        ax.set_ylim(0, 6)
        ax.set_xticks(procs)
        ax.set_xlabel("Processes / threads (p)")
        ax.set_title(machine["label"])
    axes[0].set_ylabel(f"Phase speed-up vs sequential (N = {n:,})")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Training vs validation phase: which part of the epoch scales", fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    save(fig, "b5_fig08_phase_speedup.png")


def fig_comm(rows):
    procs = [p for p in sorted({r["processes"] for r in rows}) if p > 1]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, machine in zip(axes, MACHINES):
        sub = select(rows, machine=machine["label"], strategy="dataparallel")
        for n in SIZES_PLOTTED:
            xs, ys = series([r for r in select(sub, train_size=n) if r["processes"] > 1], "processes", "comm_share")
            ax.plot(xs, [100 * y for y in ys], color=SIZE_COLOR[n], marker=SIZE_MARKER[n], label=f"N = {n:,}")
        core_marker(ax, sub)
        ax.set_xticks(procs)
        ax.set_ylim(0, None)
        ax.set_xlabel("Processes (p)")
        ax.set_title(f"{machine['label']} - data-parallel")
    axes[0].set_ylabel("All-reduce + barrier wait (% of total time)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Communication / synchronisation share of run time", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    save(fig, "b5_fig09_communication_share.png")

    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for machine in MACHINES:
        sub = select(rows, machine=machine["label"], strategy="dataparallel", train_size=40000)
        xs, ys = series([r for r in sub if r["processes"] > 1], "processes", "comm_ms_per_step")
        ax.plot(xs, ys, color=MACHINE_COLOR[machine["key"]], marker="o", label=machine["label"])
        ax.annotate(machine["label"], (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                    fontsize=7, color=INK_2, va="center")
    ax.set_xticks(procs)
    ax.set_ylim(0, None)
    ax.set_xlabel("Processes (p)")
    ax.set_ylabel("All-reduce time per optimizer step (ms)")
    ax.set_title(f"Gradient all-reduce cost (N = 40,000; {ALLREDUCE_BYTES / 1e6:.2f} MB per rank)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "b5_fig10_allreduce_ms_per_step.png")


def fig_size_model(model):
    procs = sorted({r["processes"] for r in model})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for ax, column, title in ((axes[0], "per_sample_speedup", "Per-sample (N-proportional) cost"),
                              (axes[1], "fixed_cost_speedup", "Fixed (N-independent) cost")):
        ax.plot(procs, procs, color=INK_3, linestyle="--", linewidth=1, label="Ideal (S = p)")
        for machine in MACHINES:
            for strategy in STRATEGIES:
                xs, ys = series(select(model, machine=machine["label"], strategy=strategy), "processes", column)
                ax.plot(xs, ys, color=MACHINE_COLOR[machine["key"]], **STRATEGY_STYLE[strategy],
                        label=f"{machine['label']} - {STRATEGY_LABEL[strategy]}")
        ax.set_ylim(0, 6)
        ax.set_xticks(procs)
        ax.set_xlabel("Processes / threads (p)")
        ax.set_title(title)
    axes[0].set_ylabel("Speed-up of fitted cost term")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Linear model T(N) = a + b*N: speed-up of the fixed term a and the per-sample term b",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    save(fig, "b5_fig11_fixed_vs_per_sample_speedup.png")


def fig_best_time(rows, best):
    sizes = sorted({r["train_size"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    width = 0.27
    colors = {"seq": INK_3, "dataparallel": "#2a78d6", "intraop": "#1baf7a"}
    for ax, machine in zip(axes, MACHINES):
        x = np.arange(len(sizes))
        seq = [select(rows, machine=machine["label"], strategy="intraop", processes=1, train_size=n)[0]["mean_total_s"]
               for n in sizes]
        ax.bar(x - width, seq, width, color=colors["seq"], label="Sequential (p = 1)", edgecolor=SURFACE)
        for k, strategy in enumerate(STRATEGIES):
            picks = [select(best, machine=machine["label"], strategy=strategy, train_size=n)[0] for n in sizes]
            pos = x + k * width
            ax.bar(pos, [b["best_time_s"] for b in picks], width, color=colors[strategy], edgecolor=SURFACE,
                   label=f"Best {STRATEGY_LABEL[strategy].lower()}")
            for xi, b in zip(pos, picks):
                ax.annotate(f"p={b['best_processes']}", (xi, b["best_time_s"]), xytext=(0, 2),
                            textcoords="offset points", ha="center", fontsize=5.5, color=INK_2, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{n / 1000:g}k" for n in sizes])
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Training-set size N")
        ax.set_title(machine["label"])
    axes[0].set_ylabel("Mean time per trial (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Sequential vs best parallel configuration (label = best p)", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    save(fig, "b5_fig12_sequential_vs_best_parallel.png")


# ------------------------------------------------------------------- main --
def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    metrics, validation, correctness, problems = [], [], [], []
    for machine in MACHINES:
        runs = load_runs(machine)
        rows, issues = validate(machine, runs)
        validation += rows
        problems += issues
        metrics += build_metrics(machine, runs)
        correctness += load_correctness(machine)
    amdahl = amdahl_fit(metrics)
    model = size_model(metrics)
    best = best_configs(metrics)
    cv_flags = [dict(machine=r["machine"], strategy=r["strategy"], processes=r["processes"],
                     train_size=r["train_size"], cv_pct=r["cv_pct"], mean_total_s=r["mean_total_s"])
                for r in metrics if r["cv_pct"] > CV_LIMIT_PCT]

    write_csv(TABLES / "b5_input_validation.csv", validation)
    write_csv(TABLES / "b5_correctness_checks.csv", correctness)
    write_csv(TABLES / "b5_metrics_all.csv", [{k: v for k, v in r.items() if k != "machine_key"} for r in metrics])
    write_csv(TABLES / "b5_best_configuration.csv", best)
    write_csv(TABLES / "b5_amdahl_fit.csv", amdahl)
    write_csv(TABLES / "b5_size_model.csv", model)
    write_csv(TABLES / "b5_cv_flags.csv", cv_flags or [dict(note="no rows above 5% CV")])
    for machine in MACHINES:
        for strategy in STRATEGIES:
            for column, tag, digits in (("mean_total_s", "time_s", 2), ("speedup_vs_seq", "speedup_vs_seq", 3),
                                        ("efficiency_vs_seq", "efficiency_vs_seq", 3),
                                        ("speedup_vs_own_p1", "speedup_vs_own_p1", 3)):
                header, body = wide(metrics, machine["label"], strategy, column, digits)
                with open(TABLES / f"b5_{machine['key']}_{strategy}_{tag}_wide.csv", "w", newline="",
                          encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(header)
                    writer.writerows([[row[0].replace(",", "")] + row[1:] for row in body])

    write_markdown(metrics, validation, correctness, amdahl, model, best, cv_flags)

    style()
    grid_by_size(metrics, "mean_total_s", "Mean time per trial (s, log scale)",
                 "Execution time vs number of processes / threads", "b5_fig01_execution_time.png", log_y=True)
    grid_by_size(metrics, "speedup_vs_seq", "Speed-up vs sequential",
                 "Speed-up vs the sequential baseline", "b5_fig02_speedup_vs_p.png", ideal="linear")
    grid_by_size(metrics, "efficiency_vs_seq", "Efficiency E = S / p",
                 "Parallel efficiency vs the sequential baseline", "b5_fig03_efficiency_vs_p.png", ideal="one")
    fig_scalability(metrics)
    fig_cross_arch(metrics)
    fig_breakdown(metrics)
    fig_karp_flatt(metrics)
    fig_phase(metrics)
    fig_comm(metrics)
    fig_size_model(model)
    fig_best_time(metrics, best)

    print(f"Validated {len(validation)} runs; problems: {len(problems)}")
    for problem in problems:
        print("  PROBLEM:", problem)
    failed = [c for c in correctness if not c["passed"]]
    print(f"Correctness comparisons: {len(correctness)}, failed: {len(failed)}")
    print(f"Rows with CV > {CV_LIMIT_PCT}%: {len(cv_flags)}")
    print(f"Wrote {TABLES} and {FIGURES}")


def write_markdown(metrics, validation, correctness, amdahl, model, best, cv_flags):
    out = ["# B5 generated tables", "",
           "Generated by `b5_analysis.py` from the raw B3/B4 run folders; do not edit by hand.",
           "Sequential baseline T_seq = intra-op p=1 run on the same machine (Stage 1 code path).",
           "S = T_seq / T_p, E = S / p, Karp-Flatt e = (1/S - 1/p) / (1 - 1/p).", ""]

    ok = sum(r["all_ok"] for r in validation)
    out += ["## T1. Input validation", "",
            f"{ok}/{len(validation)} runs pass every check (eligible, complete, 18 trials / 180 epochs / "
            "6 summary rows, summary = recomputed means, Stage 1 configuration, dataset hashes, "
            "thread settings, source hashes equal to this repository).", ""]

    out += ["## T2. Sequential baseline (intra-op p=1)", ""]
    sizes = sorted({r["train_size"] for r in metrics})
    body = []
    for n in sizes:
        cells = [f"{n:,}"]
        for machine in MACHINES:
            r = select(metrics, machine=machine["label"], strategy="intraop", processes=1, train_size=n)[0]
            cells += [f"{r['mean_total_s']:.2f} ± {r['std_total_s']:.2f}", f"{r['mean_train_s']:.2f}",
                      f"{r['mean_val_s']:.2f}"]
        body.append(cells)
    header = ["N"] + [f"{m['label']} {c}" for m in MACHINES for c in ("total (s)", "train (s)", "val (s)")]
    out += [md_table(header, body), ""]

    for machine in MACHINES:
        for strategy in STRATEGIES:
            for column, title, digits in (("mean_total_s", "mean time (s)", 2),
                                          ("speedup_vs_seq", "speed-up vs sequential", 2),
                                          ("efficiency_vs_seq", "efficiency vs sequential", 2)):
                header, body = wide(metrics, machine["label"], strategy, column, digits)
                out += [f"### {machine['label']} - {strategy} - {title}", "", md_table(header, body), ""]

    out += ["## T3. Best configuration per size", ""]
    body = [[b["machine"], b["strategy"], f"{b['train_size']:,}", b["best_processes"], f"{b['best_time_s']:.2f}",
             f"{b['seq_time_s']:.2f}", f"{b['speedup_vs_seq']:.2f}", f"{b['efficiency_vs_seq']:.2f}",
             f"{b['time_saved_pct']:.1f}%"] for b in best]
    out += [md_table(["Machine", "Strategy", "N", "best p", "T_best (s)", "T_seq (s)", "S", "E", "time saved"],
                     body), ""]

    out += ["## T4. N = 40,000 detail", ""]
    body = []
    for r in sorted(select(metrics, train_size=40000), key=lambda r: (r["machine"], r["strategy"], r["processes"])):
        body.append([r["machine"], r["strategy"], r["processes"], f"{r['mean_total_s']:.2f}",
                     f"{r['speedup_vs_seq']:.2f} ± {r['speedup_vs_seq_sd']:.2f}", f"{r['efficiency_vs_seq']:.2f}",
                     f"{r['speedup_vs_own_p1']:.2f}", fmt(r["karp_flatt_e"], 3),
                     f"{r['train_phase_speedup']:.2f}", f"{r['val_phase_speedup']:.2f}",
                     f"{100 * r['comm_share']:.1f}%", f"{r['cpu_wall_ratio']:.2f}",
                     f"{r['cpu_seconds_vs_seq']:.2f}", f"{r['cv_pct']:.1f}"])
    out += [md_table(["Machine", "Strategy", "p", "T (s)", "S vs seq", "E", "S vs own p1", "Karp-Flatt e",
                      "train-phase S", "val-phase S", "comm share", "CPU/wall", "CPU-s vs seq", "CV %"], body), ""]

    out += ["## T5. Amdahl fit (p <= physical cores)", ""]
    body = [[a["machine"], a["strategy"], f"{a['train_size']:,}", a["fit_processes"],
             f"{a['serial_fraction_f']:.3f}", fmt(a["amdahl_ceiling"], 2), f"{a['fit_rmse_speedup']:.3f}"]
            for a in amdahl]
    out += [md_table(["Machine", "Strategy", "N", "p used", "serial fraction f", "ceiling 1/f", "RMSE"], body), ""]

    out += ["## T6. Size model T(N) = a + b*N", ""]
    body = [[m["machine"], m["strategy"], m["processes"], f"{m['fixed_cost_s']:.2f}",
             f"{m['per_1000_samples_s']:.3f}", f"{m['r2_total']:.4f}", f"{m['mean_val_s']:.2f}",
             f"{m['per_sample_speedup']:.2f}", f"{m['fixed_cost_speedup']:.2f}"] for m in model]
    out += [md_table(["Machine", "Strategy", "p", "a fixed (s)", "b (s per 1k images)", "R²",
                      "validation (s)", "S of b", "S of a"], body), ""]

    out += ["## T7. Data-parallel communication", ""]
    body = []
    for r in sorted(select(metrics, strategy="dataparallel"), key=lambda r: (r["machine"], r["processes"],
                                                                             r["train_size"])):
        if r["processes"] > 1 and r["train_size"] in (1000, 40000):
            body.append([r["machine"], r["processes"], f"{r['train_size']:,}", f"{r['mean_comm_s']:.2f}",
                         f"{100 * r['comm_share']:.1f}%", f"{r['comm_ms_per_step']:.2f}",
                         f"{r['allreduce_mb_per_step']:.0f}", f"{r['allreduce_gb_per_s']:.1f}",
                         f"{r['cpu_wall_ratio']:.2f}", f"{r['core_utilisation']:.2f}"])
    out += [f"All-reduce payload per rank per step: {N_PARAMS:,} parameters x 8 B = {ALLREDUCE_BYTES / 1e6:.2f} MB.",
            "Traffic = p x (p + 1) rows per step (each rank writes one row, then reads and sums all p rows);",
            "GB/s = that traffic / measured all-reduce time per step (includes barrier waiting, so a lower bound).",
            "", md_table(["Machine", "p", "N", "comm (s)", "comm share", "ms / step", "traffic MB / step",
                          "GB/s", "CPU/wall", "CPU/wall / p"], body), ""]

    out += ["## T8. Correctness checks (B2 checker, run by B3/B4)", ""]
    body = [[c["machine"], c["strategy"], c["workers"], "PASS" if c["passed"] else "FAIL",
             fmt(c["max_grad_diff"], 2), fmt(c["max_param_diff"], 2), c["step_failures"], c["epoch_failures"]]
            for c in correctness]
    out += [md_table(["Machine", "Strategy", "p", "Result", "max grad diff", "max param diff",
                      "step failures", "epoch failures"], body), ""]

    out += [f"## T9. Rows with CV > {CV_LIMIT_PCT:.0f}%", ""]
    body = [[c["machine"], c["strategy"], c["processes"], f"{c['train_size']:,}", f"{c['cv_pct']:.1f}"]
            for c in cv_flags]
    out += [md_table(["Machine", "Strategy", "p", "N", "CV %"], body) if body else "None.", ""]
    (HERE / "b5_tables.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
