"""Shared result selection and checkpoint/seed arguments for evaluation."""
import glob
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_axes():
    with (ROOT / "eval_suites/axes.yml").open() as f:
        return yaml.safe_load(f)


def load_suite(name):
    with (ROOT / "eval_suites" / f"{name}.txt").open() as f:
        tasks = [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]
    if not tasks:
        raise ValueError(f"Empty task suite: {name}")
    return tasks


def add_run_arguments(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ckpt", help="one checkpoint ID for all evaluation seeds")
    group.add_argument("--ckpts", nargs="+", help="one checkpoint ID per --seeds entry")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0],
                        help="evaluation scene seeds, not fine-tuning seeds")
    parser.add_argument("--episodes", type=int, help="override episode_num for every task")


def runs(args):
    checkpoints = args.ckpts if args.ckpts is not None else [args.ckpt] * len(args.seeds)
    if len(checkpoints) != len(args.seeds):
        raise ValueError("--ckpts and --seeds must have the same number of entries")
    result = list(zip(checkpoints, args.seeds))
    if len(set(result)) != len(result):
        raise ValueError("Duplicate checkpoint/seed pairs would count the same run twice")
    for ckpt, _ in result:
        if not ckpt or ckpt in (".", "..") or any(c in ckpt for c in "/\\*?[]"):
            raise ValueError("Use a checkpoint ID, not a filesystem path; configure paths in the policy")
    return result


def episode_target(task_config, override=None):
    with (ROOT / "task_config" / f"{task_config}.yml").open() as f:
        target = override if override is not None else int(yaml.safe_load(f)["episode_num"])
    if target <= 0:
        raise ValueError("Episode count must be positive")
    return target


def find_result(policy, task, task_config, ckpt, seed, episodes, since=0):
    """Latest valid result with exactly the requested episode count."""
    directory = ROOT / "eval_result" / task / policy / task_config / ckpt
    paths = glob.glob(str(directory / f"seed{seed}_*" / "_result.json"))
    for path in sorted(paths, key=lambda p: Path(p).stat().st_mtime_ns, reverse=True):
        try:
            if Path(path).stat().st_mtime < since:
                continue
            with open(path) as f:
                result = json.load(f)
            n, successes = result["episodes"], result["successes"]
            if type(n) is int and type(successes) is int and n == episodes and 0 <= successes <= n:
                return result
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None
