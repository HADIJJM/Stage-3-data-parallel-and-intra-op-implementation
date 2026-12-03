"""Speed-up, efficiency, Karp-Flatt and scalability tables + plots (one machine at a time).

  python analyze_speedup.py --baseline results/member06_full_*/summary.csv \
      --runs results_parallel/member06_dataparallel_p*_full_*/summary.csv \
      --out analysis_member06
Needs matplotlib (pip install matplotlib).
"""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def comm_fractions(summary_path):
    """Mean communication share of total time per N, from the sibling trials.csv."""
    trials = read(Path(summary_path).with_name("trials.csv"))
    if not trials or "comm_time_s" not in trials[0]:
        return {}
    by_n = defaultdict(list)
    for t in trials:
        by_n[int(t["train_size"])].append(float(t["comm_time_s"]) / float(t["total_time_s"]))
    return {n: statistics.mean(v) for n, v in by_n.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="Stage 1 sequential summary.csv (same machine)")
    ap.add_argument("--runs", nargs="+", required=True, help="parallel summary.csv files")
    ap.add_argument("--out", type=Path, default=Path("analysis"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    seq_rows = read(args.baseline)
    t_seq = {int(r["train_size"]): float(r["mean_total_s"]) for r in seq_rows}
    cpu = seq_rows[0]["cpu_model"]

    times, comm = defaultdict(dict), {}   # (strategy, N) -> {p: seconds}
    for path in args.runs:
        fractions = comm_fractions(path)
        for r in read(path):
            n, p = int(r["train_size"]), int(r["processes"])
            times[(r["strategy"], n)][p] = float(r["mean_total_s"])
            if n in fractions:
                comm[(r["strategy"], n, p)] = fractions[n]

    table = []
    for (strategy, n), by_p in sorted(times.items()):
        for p, t in sorted(by_p.items()):
            s_seq = t_seq[n] / t
            s_p1 = by_p[1] / t if 1 in by_p else ""
            karp = (1 / s_seq - 1 / p) / (1 - 1 / p) if p > 1 else ""
            table.append(dict(cpu_model=cpu, strategy=strategy, train_size=n, processes=p,
                              time_s=round(t, 4), seq_baseline_s=round(t_seq[n], 4),
                              speedup_vs_seq=round(s_seq, 3), efficiency_vs_seq=round(s_seq / p, 3),
                              speedup_vs_p1=round(s_p1, 3) if s_p1 != "" else "",
                              efficiency_vs_p1=round(s_p1 / p, 3) if s_p1 != "" else "",
                              karp_flatt_serial_fraction=round(karp, 3) if karp != "" else "",
                              comm_fraction=round(comm.get((strategy, n, p), float("nan")), 3)))
    with open(args.out / "speedup_table.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    for strategy in sorted({row["strategy"] for row in table}):
        rows = [r for r in table if r["strategy"] == strategy]
        sizes = sorted({r["train_size"] for r in rows})
        procs = sorted({r["processes"] for r in rows})
        for metric, ylabel, ideal in (("speedup_vs_seq", "Speed-up vs sequential baseline", True),
                                      ("efficiency_vs_seq", "Efficiency (speed-up / p)", False)):
            plt.figure(figsize=(6, 4))
            for n in sizes:
                pts = [(r["processes"], r[metric]) for r in rows if r["train_size"] == n]
                plt.plot(*zip(*pts), marker="o", label=f"N={n:,}")
            plt.plot(procs, procs if ideal else [1] * len(procs), "k--", label="ideal")
            plt.xlabel("Processes / threads (p)")
            plt.ylabel(ylabel)
            plt.xticks(procs)
            plt.title(f"{strategy} - {cpu}", fontsize=9)
            plt.legend(fontsize=7)
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(args.out / f"{strategy}_{metric}.png", dpi=200)
            plt.close()
        plt.figure(figsize=(6, 4))   # scalability across input size
        for p in procs:
            pts = [(r["train_size"], r["speedup_vs_seq"]) for r in rows if r["processes"] == p]
            plt.plot(*zip(*pts), marker="o", label=f"p={p}")
        plt.xscale("log")
        plt.xlabel("Training set size N")
        plt.ylabel("Speed-up vs sequential baseline")
        plt.title(f"{strategy}: scalability with input size - {cpu}", fontsize=9)
        plt.legend(fontsize=7)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(args.out / f"{strategy}_scalability_vs_N.png", dpi=200)
        plt.close()
    print(f"Wrote {args.out}/speedup_table.csv and plots")


if __name__ == "__main__":
    main()
