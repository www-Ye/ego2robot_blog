#!/usr/bin/env python3
"""Run the disentangled out-of-distribution evaluation.

Expands eval_suites/axes.yml into (task, task_config, seed) cells and evaluates
each one through the policy's own eval.sh, so a policy that already works with
plain RoboTwin needs no changes.

    python script/eval_disentangled.py --policy Your_Policy --ckpt steps_50000 --axes all
    python script/eval_disentangled.py --policy Your_Policy --ckpt steps_50000 \
        --axes random_background,random_light --seeds 1 --gpus 0,1,2,3
    python script/eval_disentangled.py --policy Your_Policy --ckpt steps_50000 --axes all --dry-run

Cells that already have a complete result on disk are skipped, so rerunning
after a crash only does the work that is still missing.
"""
import argparse
import os
import subprocess
import sys
import time

from eval_results import add_run_arguments, episode_target, find_result, load_axes, load_suite, runs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_cells(axes, args):
    leaf = axes["leaf"]
    if args.axes == "all":
        names = list(leaf)
    else:
        names = [a.strip() for a in args.axes.split(",") if a.strip()]
        unknown = [a for a in names if a not in leaf]
        if unknown:
            raise SystemExit(f"unknown axes: {', '.join(unknown)}\n"
                             f"available: {', '.join(leaf)}")

    cells = []
    for ckpt, seed in runs(args):
        for name in names:
            spec = leaf[name]
            tasks = args.tasks or load_suite(spec["suite"])
            need = episode_target(spec["task_config"], args.episodes)
            for task in tasks:
                cells.append({"axis": name, "task": task, "seed": seed, "ckpt": ckpt,
                              "task_config": spec["task_config"],
                              "episodes": need, "env": spec.get("env", {})})
    return cells


def launch(cell, gpu, args):
    log_path = os.path.join(ROOT, "eval_result", "_logs", args.policy, cell["ckpt"], f"seed{cell['seed']}",
                            cell["axis"], f"{cell['task']}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    env = dict(os.environ)
    env["ROBOTWIN_EVAL_EPISODES"] = str(cell["episodes"])
    # Pin the renderer to one device. eval.sh sets CUDA_VISIBLE_DEVICES too, but
    # leaving every GPU visible makes SAPIEN's first take_picture stall for
    # minutes instead of seconds, so do not rely on the policy script for it.
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    env["EGL_VISIBLE_DEVICES"] = str(gpu)
    env.update({k: str(v) for k, v in cell["env"].items()})

    cmd = ["bash", "eval.sh", cell["task"], cell["task_config"], cell["ckpt"],
           str(cell["seed"]), str(gpu)]
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, cwd=os.path.join(ROOT, "policy", args.policy),
                            env=env, stdout=log, stderr=subprocess.STDOUT)
    return proc, log, log_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="directory name under policy/")
    add_run_arguments(ap)
    ap.add_argument("--axes", default="all", help="'all' or a comma-separated subset")
    ap.add_argument("--tasks", nargs="+", default=None,
                    help="restrict to these tasks instead of the axis suite")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU ids; one cell per GPU")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="rerun cells that already finished")
    args = ap.parse_args()

    eval_sh = os.path.join(ROOT, "policy", args.policy, "eval.sh")
    if not os.path.isfile(eval_sh):
        raise SystemExit(f"no eval.sh for policy '{args.policy}': {eval_sh}")

    # dict.fromkeys keeps the order and drops repeats -- a repeated id would let
    # two cells claim the same GPU and then starve the scheduler of a free slot.
    gpus = list(dict.fromkeys(g.strip() for g in args.gpus.split(",") if g.strip()))
    if not gpus:
        ap.error("--gpus must name at least one device")
    cells = build_cells(load_axes(), args)

    pending, skipped = [], 0
    for cell in cells:
        have = find_result(args.policy, cell["task"], cell["task_config"],
                           cell["ckpt"], cell["seed"], cell["episodes"])
        if have is not None and not args.force:
            skipped += 1
            continue
        pending.append(cell)

    print(f"{len(cells)} cells, {skipped} already complete, {len(pending)} to run "
          f"on {len(gpus)} GPU(s)")
    if args.dry_run:
        for cell in pending:
            print(f"  {cell['axis']:20s} {cell['task']:28s} {cell['task_config']:26s} "
                  f"ckpt={cell['ckpt']} seed={cell['seed']} eps={cell['episodes']}"
                  + (f" env={cell['env']}" if cell["env"] else ""))
        return 0
    if not pending:
        return 0

    running = []  # (proc, log, cell, gpu, started)
    queue = list(pending)
    done = failed = 0
    while queue or running:
        while queue and len(running) < len(gpus):
            busy = {gpu for _, _, _, gpu, _ in running}
            gpu = next(g for g in gpus if g not in busy)
            cell = queue.pop(0)
            started = time.time()
            proc, log, log_path = launch(cell, gpu, args)
            running.append((proc, log, cell, gpu, started))
            print(f"[start] {cell['axis']}/{cell['task']} {cell['ckpt']}/seed{cell['seed']} "
                  f"gpu{gpu} -> {os.path.relpath(log_path, ROOT)}")

        time.sleep(5)
        for entry in list(running):
            proc, log, cell, gpu, started = entry
            if proc.poll() is None:
                continue
            running.remove(entry)
            log.close()
            done += 1
            result = find_result(args.policy, cell["task"], cell["task_config"],
                                 cell["ckpt"], cell["seed"], cell["episodes"], since=started)
            ok = proc.returncode == 0 and result is not None
            failed += not ok
            mins = (time.time() - started) / 60
            status = "ok" if ok else f"failed (rc={proc.returncode}, result={'present' if result else 'missing'})"
            print(f"[{done}/{len(pending)}] {cell['axis']}/{cell['task']} "
                  f"seed{cell['seed']} {status} ({mins:.1f} min)")

    print(f"finished: {done - failed} ok, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
