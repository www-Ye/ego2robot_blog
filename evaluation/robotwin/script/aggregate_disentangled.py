#!/usr/bin/env python3
"""Collect eval_result/ into the disentangled evaluation table.

    python script/aggregate_disentangled.py --policy Your_Policy --ckpt steps_50000
    python script/aggregate_disentangled.py --policy Your_Policy --ckpt steps_50000 --seeds 0 1 2

A cell's success rate pools every episode of every task in its suite, so it is
successes / episodes rather than a mean of per-task rates; with the standard 50
episodes per task the two agree. Cells whose suite is not fully covered print as
``--`` and are listed at the bottom instead of being averaged over whatever
happens to be on disk.
"""
import argparse
import statistics
import sys

from eval_results import add_run_arguments, episode_target, find_result, load_axes, load_suite, runs


def axis_rate(policy, axis_spec, ckpt, seed, override=None):
    """Return (rate_pct, found, total, missing) for one axis and run."""
    tasks = load_suite(axis_spec["suite"])
    need = episode_target(axis_spec["task_config"], override)
    episodes = successes = found = 0
    missing = []
    for task in tasks:
        r = find_result(policy, task, axis_spec["task_config"], ckpt, seed, need)
        if r is None:
            missing.append(task)
            continue
        found += 1
        episodes += r["episodes"]
        successes += r["successes"]
    rate = 100.0 * successes / episodes if episodes else None
    return rate, found, len(tasks), missing


def fmt(value):
    return "--" if value is None else f"{value:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    add_run_arguments(ap)
    ap.add_argument("--partial", action="store_true",
                    help="report axes whose suite is incomplete instead of '--'")
    args = ap.parse_args()

    axes = load_axes()
    leaf = axes["leaf"]
    col_of = {name: spec["column"] for name, spec in leaf.items()}
    axis_of = {spec["column"]: name for name, spec in leaf.items()}

    # Per-run leaf rates and coverage.
    run_list = runs(args)
    per_run = {}
    gaps = []
    for ckpt, seed in run_list:
        rates = {}
        for name, spec in leaf.items():
            rate, found, total, missing = axis_rate(args.policy, spec, ckpt, seed, args.episodes)
            complete = found == total
            if missing:
                gaps.append((ckpt, seed, col_of[name], found, total, missing))
            rates[name] = rate if (complete or args.partial) else None
        per_run[(ckpt, seed)] = rates

    def aggregate(rates, members):
        vals = [rates[m] for m in members if rates.get(m) is not None]
        return statistics.fmean(vals) if len(vals) == len(members) else None

    headers = list(axes["column_order"]) + list(axes["aggregate_order"])
    print(f"policy={args.policy}; std is the sample std across the listed checkpoint/evaluation-seed pairs.\n")
    if args.partial:
        print("Partial coverage enabled; rows with missing tasks are incomplete.\n")
    print("| checkpoint / eval seed | " + " | ".join(headers) + " |")
    print("|" + "---|" * (len(headers) + 1))

    table = {}
    for ckpt, seed in run_list:
        rates = per_run[(ckpt, seed)]
        row = [rates.get(axis_of[c]) for c in axes["column_order"]]
        row += [aggregate(rates, axes["aggregate"][a]) for a in axes["aggregate_order"]]
        table[(ckpt, seed)] = row
        print(f"| {ckpt} / {seed} | " + " | ".join(fmt(v) for v in row) + " |")

    if len(run_list) > 1:
        cells = []
        for i in range(len(headers)):
            vals = [table[run][i] for run in run_list if table[run][i] is not None]
            if len(vals) != len(run_list):
                cells.append("--")
            else:
                cells.append(f"{statistics.fmean(vals):.1f} ({statistics.stdev(vals):.1f})")
        print("| mean (std) | " + " | ".join(cells) + " |")

    if gaps:
        print("\nincomplete axes:")
        for ckpt, seed, column, found, total, missing in gaps:
            shown = " ".join(missing[:6]) + (f" +{len(missing) - 6} more" if len(missing) > 6 else "")
            print(f"  {ckpt}/seed{seed} {column:8s} {found}/{total} tasks   missing or wrong episode count: {shown}")
    else:
        print("\nall axes complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
