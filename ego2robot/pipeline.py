"""Pipeline orchestrator — runs stages with joblib parallelism over demos.

Usage:
    # Sequential (single demo, for debugging)
    python scripts/run_pipeline.py --config configs/arx.yaml --demo-dir /path/to/demo

    # Parallel (batch processing)
    python scripts/run_pipeline.py --config configs/arx.yaml
"""

import os
import json
import time
import logging
import socket
import datetime
from pathlib import Path
from typing import List

import numpy as np
from omegaconf import DictConfig, OmegaConf

from ego2robot.processors.base_processor import (
    enumerate_demos,
)

logger = logging.getLogger(__name__)

# ── Stage definitions ────────────────────────────────────

# All stages in execution order.  Each entry:
#   (name, module_path, class_name, gpu_fraction)
STAGE_DEFS = [
    ("subtask",          "ego2robot.processors.subtask_processor",               "SubtaskProcessor",               0.0),
    ("base_egodex",      "ego2robot.processors.data_sources.egodex_processor",   "EgoDexProcessor",                0.3),
    ("base_vitra",       "ego2robot.processors.data_sources.vitra_processor",    "VitraProcessor",                 0.3),
    ("base_egoverse",   "ego2robot.processors.data_sources.egoverse_processor", "EgoVerseProcessor",              0.3),
    # raw-video path (arx / acone): pure video -> depth/pose -> hand reconstruction
    ("depth_pose",       "ego2robot.processors.depth_pose_processor",            "DepthPoseProcessor",             0.5),
    ("hand",             "ego2robot.processors.hand_processor",                  "HandProcessor",                  0.3),
    ("hand_detect",      "ego2robot.processors.hand_processor",                  "HandDetectProcessor",            0.3),
    ("dynhamr",          "ego2robot.processors.hand_processor",                  "DynHaMRProcessor",               0.0),
    ("action",           "ego2robot.processors.action_processor",                "ActionProcessor",                0.0),
    ("smoothing",        "ego2robot.processors.smoothing_processor",             "SmoothingProcessor",             0.0),
    ("arm_segmentation", "ego2robot.processors.segmentation_processor",          "ArmSegmentationProcessorPlus",   0.3),
    ("hand_inpaint",     "ego2robot.processors.handinpaint_processor",           "HandInpaintProcessorPlus",       0.3),
    ("robot_inpaint",    "ego2robot.processors.robot_inpaint.processor",         "RobotInpaintProcessor",          0.0),
]

# GPU-heavy stages that benefit from loky backend
GPU_STAGES = {"base_egodex", "base_vitra", "base_egoverse", "depth_pose",
              "hand", "hand_detect", "arm_segmentation", "hand_inpaint"}


def resolve_modes(cfg: DictConfig) -> List[str]:
    """Resolve which stages to run from config."""
    mode = cfg.get("mode", [])
    all_names = [s[0] for s in STAGE_DEFS]
    if isinstance(mode, str):
        mode = [m.strip() for m in mode.split(",")]
    if not mode or any(m not in all_names for m in mode):
        raise ValueError("Specify valid stages in config.mode or --mode; use the source-specific config for a full run")
    return list(mode)


def load_processor_class(name: str):
    """Import and return processor class for a stage."""
    for sname, mod_path, cls_name, gpu_frac in STAGE_DEFS:
        if sname == name:
            mod = __import__(mod_path, fromlist=[cls_name])
            cls = getattr(mod, cls_name)
            cls.name = name
            cls.gpu_fraction = gpu_frac
            return cls
    raise ValueError(f"Unknown stage: {name}")


# ── Balanced splitting ──────────────────────────────────

def _balanced_split(demos: List[str], n_chunks: int, cfg) -> List[List[str]]:
    """Split demos into balanced chunks using episode lengths if available.

    Uses greedy load-balancing: sort by length descending, assign each demo
    to the chunk with the smallest total length so far. Falls back to
    np.array_split if lengths are not available.
    """
    if n_chunks <= 1:
        return [demos]

    # Try to read episode lengths from episodes.jsonl
    lengths = {}
    lerobot_root = cfg.get("lerobot_data_root", "") or cfg.get("egodex_data_root", "")
    if lerobot_root:
        episodes_path = os.path.join(lerobot_root, "meta", "episodes.jsonl")
        if os.path.exists(episodes_path):
            try:
                import json as _json
                with open(episodes_path, 'r') as f:
                    for line in f:
                        ep = _json.loads(line)
                        lengths[str(ep['episode_index'])] = ep.get('length', 100)
            except Exception:
                pass

    if not lengths:
        # Fallback: equal split
        return [list(c) for c in np.array_split(demos, n_chunks)]

    # Greedy load-balanced assignment
    demo_lens = [(d, lengths.get(Path(d).name, 100)) for d in demos]
    demo_lens.sort(key=lambda x: -x[1])  # longest first

    chunks = [[] for _ in range(n_chunks)]
    chunk_totals = [0] * n_chunks

    for demo, length in demo_lens:
        # Assign to chunk with smallest total
        min_idx = chunk_totals.index(min(chunk_totals))
        chunks[min_idx].append(demo)
        chunk_totals[min_idx] += length

    # Log balance
    if chunk_totals:
        logger.info(f"  Chunk balance: min={min(chunk_totals)} max={max(chunk_totals)} "
                     f"ratio={max(chunk_totals)/max(min(chunk_totals),1):.2f}")

    # Shuffle the *order within each chunk* so long demos don't all hit workers
    # at the same phase (worker 0 starts its longest, worker 1 starts its longest,
    # ... → 64 long videos running concurrently → memory spike). With shuffle each
    # worker's long demos land at random positions, staggering peaks across time.
    import random
    for chunk in chunks:
        random.shuffle(chunk)

    return chunks


# ── Distributed rank detection ──────────────────────────

def _detect_distributed_rank():
    """Auto-detect worker rank and world size from common distributed env vars.

    Checks (in order): manual WORKER_ID/NUM_WORKERS, RANK/WORLD_SIZE,
    SLURM_PROCID/SLURM_NTASKS, PMI_RANK/PMI_SIZE, OMPI_COMM_WORLD_RANK/SIZE.
    Returns (worker_id, num_workers) or (0, 1) if not in distributed mode.
    """
    env_pairs = [
        ("WORKER_ID", "NUM_WORKERS"),
        ("RANK", "WORLD_SIZE"),
        ("SLURM_PROCID", "SLURM_NTASKS"),
        ("PMI_RANK", "PMI_SIZE"),
        ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"),
    ]
    for rank_var, size_var in env_pairs:
        if rank_var in os.environ and size_var in os.environ:
            return int(os.environ[rank_var]), int(os.environ[size_var])
    return 0, 1


# ── Demo enumeration ─────────────────────────────────────

def get_demo_folders(cfg: DictConfig) -> List[str]:
    """Get list of demo folder paths to process.

    For lerobot-format datasets (EgoVerse, ViTRA, EgoDex), reads episodes.jsonl
    and applies exclude files. For disk-based datasets, scans directories.
    """
    # If a single demo-dir was specified
    if hasattr(cfg, '_demo_dir') and cfg._demo_dir:
        return [cfg._demo_dir]

    raw_copies = {}
    # Lerobot-format: read episode list from episodes.jsonl + exclude
    if cfg.get("lerobot_data_root", "") or cfg.get("egodex_data_root", ""):
        lerobot_root = cfg.get("lerobot_data_root", "") or cfg.get("egodex_data_root", "")
        demo_paths = _get_lerobot_demo_list(lerobot_root, cfg)
    else:
        # Raw-video processors consume absolute paths in the output tree.
        # Preserve the original inputs when input and output roots differ.
        root = (Path(cfg.processed_data_root_dir) / cfg.get("demo_name", "")).resolve()
        data_root = (Path(cfg.data_root_dir) / cfg.get("demo_name", "")).resolve()
        outputs = {str(d.resolve()) for d in enumerate_demos(root)}
        for source in enumerate_demos(data_root):
            destination = root / source.relative_to(data_root)
            outputs.add(str(destination))
            if not destination.exists():
                raw_copies[str(destination)] = source
        demo_paths = sorted(outputs)

    # Apply filters
    if cfg.get("target_folders"):
        tf = cfg.target_folders
        targets = set(tf.split(",") if isinstance(tf, str) else [str(f) for f in tf])
        demo_paths = [d for d in demo_paths if Path(d).name in targets]

    if cfg.get("demo_range"):
        rng = str(cfg.demo_range).strip()
        if rng.startswith("-"):
            demo_paths = demo_paths[:int(rng[1:])]
        elif rng.endswith("-"):
            demo_paths = demo_paths[int(rng[:-1]):]
        elif "-" in rng:
            lo, hi = rng.split("-")
            demo_paths = demo_paths[int(lo):int(hi)]

    if cfg.get("max_demos"):
        demo_paths = demo_paths[:cfg.max_demos]

    # Multi-machine sharding: config > env vars (SLURM/RANK/MPI)
    num_workers = cfg.get("num_workers")
    worker_id = cfg.get("worker_id")
    if num_workers is not None:
        num_workers = int(num_workers)
        worker_id = int(worker_id or 0)
    else:
        worker_id, num_workers = _detect_distributed_rank()

    if num_workers > 1:
        import random
        random.Random(42).shuffle(demo_paths)
        chunks = [list(c) for c in np.array_split(demo_paths, num_workers)]
        demo_paths = chunks[worker_id] if worker_id < len(chunks) else []
        logger.info(f"[SHARD] worker {worker_id}/{num_workers}, "
                     f"processing {len(demo_paths)}/{sum(len(c) for c in chunks)} demos")

    if raw_copies:
        import shutil
        for destination in demo_paths:
            if destination in raw_copies:
                shutil.copytree(raw_copies[destination], destination)
    return demo_paths


def _get_lerobot_demo_list(lerobot_root: str, cfg) -> List[str]:
    """Build demo list from episodes.jsonl, filtering out excluded episodes."""
    import json as _json

    meta_dir = os.path.join(lerobot_root, "meta")
    episodes_path = os.path.join(meta_dir, "episodes.jsonl")

    if not os.path.exists(episodes_path):
        logger.warning(f"episodes.jsonl not found at {episodes_path}, falling back to disk scan")
        root = cfg.processed_data_root_dir
        return [str(d) for d in enumerate_demos(root, cfg.get("chunk_size", 1000))]

    # Load exclude sets from all exclude_*.json files
    excluded = set()
    if os.path.isdir(meta_dir):
        for fname in os.listdir(meta_dir):
            if fname.startswith("exclude_episode") and fname.endswith(".json"):
                try:
                    with open(os.path.join(meta_dir, fname), 'r') as f:
                        data = _json.load(f)
                    excluded.update(int(e) for e in data.get("excluded_episodes", []))
                except Exception:
                    pass

    # Also apply config-level exclude_demos
    exclude_demos_cfg = cfg.get("exclude_demos", None)
    if exclude_demos_cfg is not None:
        if isinstance(exclude_demos_cfg, str):
            excluded.update(int(e.strip()) for e in exclude_demos_cfg.split(","))
        else:
            excluded.update(int(e) for e in exclude_demos_cfg)

    # Read episodes, skip excluded
    all_episodes = []
    with open(episodes_path, 'r', encoding='utf-8') as f:
        for line in f:
            ep = _json.loads(line)
            ep_idx = ep['episode_index']
            if ep_idx in excluded:
                continue
            all_episodes.append(str(ep_idx))

    logger.info(f"[LEROBOT] {len(all_episodes)} episodes "
                 f"(excluded {len(excluded)} "
                 f"from {os.path.basename(lerobot_root)})")

    return all_episodes


# ── Logging ──────────────────────────────────────────────

def init_log_dir(cfg: DictConfig) -> Path:
    """Create per-run log directory."""
    log_root = Path(cfg.get("log_root", "logs"))
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    host = socket.gethostname()[:20]
    log_dir = log_root / f"run_{ts}_{host}"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Save config snapshot
    OmegaConf.save(cfg, str(log_dir / "config.yaml"))

    info = {
        "timestamp": ts,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "modes": resolve_modes(cfg),
    }
    with open(log_dir / "run_info.json", "w") as f:
        json.dump(info, f, indent=2)

    return log_dir


def load_resume_set(cfg: DictConfig, stage: str) -> set:
    """Load completed demo IDs from a previous run's logs."""
    resume_log = cfg.get("resume_log")
    if not resume_log:
        return set()

    log_root = Path(cfg.get("log_root", "logs"))
    resume_dir = log_root / resume_log
    if not resume_dir.exists():
        return set()

    done = set()
    for f in resume_dir.glob(f"worker_*_{stage}.jsonl"):
        for line in open(f):
            entry = json.loads(line)
            if entry.get("status") == "ok":
                done.add(entry["demo"])
    return done


def log_result(log_dir: Path, stage: str, demo: str, status: str,
               error: str = "", elapsed: float = 0, worker: int = 0):
    """Append a result line to the per-worker JSONL log."""
    log_file = log_dir / f"worker_{worker}_{stage}.jsonl"
    entry = {
        "time": datetime.datetime.now().isoformat(),
        "worker": worker,
        "demo": demo,
        "status": status,
        "elapsed_s": round(elapsed, 2),
    }
    if error:
        entry["error"] = error
    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


# ── Parallel runner (joblib) ─────────────────────────────

def _process_chunk(chunk_demos, worker_id, stage_name, cfg, log_dir,
                   visible_devices, bind_gpu=True):
    """Process a chunk of demos for one stage. Module-level for pickle compatibility.

    Writes a JSONL line to worker_{id}_{stage}.jsonl after each demo completes,
    so progress is visible mid-stage and preserved if a worker crashes.

    IMPORTANT: sets CUDA_VISIBLE_DEVICES BEFORE importing torch. This is only
    effective if the worker process has not already imported torch — caller
    must ensure workers are FRESH (shutdown loky executor between stages).
    """
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")
    warnings.filterwarnings("ignore", message=".*lbfgs failed to converge.*")

    # Map worker IDs within the caller's visible devices. Never re-enable CUDA
    # for an empty mask or change the parent mask in joblib's sequential mode.
    if bind_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = (
            visible_devices[worker_id % len(visible_devices)] if visible_devices else ""
        )

    import torch, gc

    # Record actual binding to help debug distribution issues
    try:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
        logger.info(f"[W{worker_id}|{stage_name}] CUDA_VISIBLE_DEVICES={visible} "
                    f"(pid={os.getpid()}, torch sees {torch.cuda.device_count()} GPU)")
    except Exception:
        pass

    # Pre-populate folder cache to avoid expensive directory scans in worker
    from ego2robot.processors.base_processor import BaseProcessor
    data_folder = os.path.join(cfg.data_root_dir, cfg.get("demo_name", ""))
    if not os.path.exists(data_folder):
        data_folder = os.path.join(cfg.processed_data_root_dir, cfg.get("demo_name", ""))
    cache_key = (
        data_folder,
        str(cfg.get("target_folders", None)),
        cfg.get("max_demos", None),
        cfg.get("demo_range", None),
        str(cfg.get("exclude_demos", None)),
    )
    BaseProcessor._folder_cache[cache_key] = chunk_demos

    processor_cls = load_processor_class(stage_name)
    proc = processor_cls(cfg)
    results = []
    from tqdm import tqdm
    for dp in tqdm(chunk_demos, desc=f"W{worker_id}|{stage_name}", position=worker_id, leave=False):
        if isinstance(dp, bytes):
            dp = dp.decode('utf-8')
        did = Path(dp).name
        t0 = time.time()
        try:
            proc.process_one_demo(dp)
            elapsed = time.time() - t0
            results.append(("ok", did, elapsed, ""))
            log_result(log_dir, stage_name, did, "ok", elapsed=elapsed, worker=worker_id)
        except Exception as e:
            import traceback as _tb
            _tb.print_exc()
            elapsed = time.time() - t0
            results.append(("error", did, elapsed, str(e)))
            log_result(log_dir, stage_name, did, "error",
                       error=str(e), elapsed=elapsed, worker=worker_id)

    close = getattr(proc, "close", None)
    if callable(close):
        close()
    gc.collect()
    torch.cuda.empty_cache()
    return results

def run_parallel(cfg: DictConfig):
    """Run pipeline with joblib parallelism (per-stage, per-demo).

    Config options:
        n_processes: default number of parallel workers (default: 1)
        stage_n_processes: dict mapping stage name → worker count override.
            Example: {arm_segmentation: 8, hand_inpaint: 16}
        workers_per_gpu: fallback for GPU stages if stage_n_processes not set.
    """
    from joblib import Parallel, delayed
    import torch

    modes = resolve_modes(cfg)
    demos = get_demo_folders(cfg)
    if not demos:
        raise FileNotFoundError("No demos found for the configured input, filters and worker shard")
    log_dir = init_log_dir(cfg)
    n_procs = cfg.get("n_processes", 1)
    workers_per_gpu = cfg.get("workers_per_gpu", None)
    stage_n_procs_cfg = cfg.get("stage_n_processes", {})
    gpu_count = torch.cuda.device_count()
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible_devices = (mask.split(",") if mask is not None
                       else [str(i) for i in range(gpu_count)])[:gpu_count]
    num_gpus = max(gpu_count, 1)

    logger.info(f"Pipeline parallel: {len(demos)} demos, {n_procs} default workers, {gpu_count} GPUs, stages={modes}")
    if stage_n_procs_cfg:
        logger.info(f"  stage_n_processes (per GPU): {dict(stage_n_procs_cfg)}")

    for stage_name in modes:
        # stage_n_processes is per-GPU, multiply by num_gpus for total
        if stage_name in stage_n_procs_cfg:
            per_gpu = int(stage_n_procs_cfg[stage_name])
            stage_n_procs = per_gpu * num_gpus
        elif stage_name in GPU_STAGES and workers_per_gpu:
            stage_n_procs = num_gpus * workers_per_gpu
        else:
            stage_n_procs = n_procs

        logger.info(f"\n{'='*60}")
        logger.info(f"Stage: {stage_name}")

        resume_set = load_resume_set(cfg, stage_name)
        skip_existing = cfg.get("skip_existing", True)

        # Filter demos using processor's staticmethod check_exists (no __init__ needed)
        processor_cls = load_processor_class(stage_name)
        to_process = []
        for dp in demos:
            did = Path(dp).name
            if did in resume_set:
                continue
            if skip_existing and processor_cls.check_exists(dp, cfg=cfg):
                continue
            to_process.append(dp)

        if not to_process:
            logger.info(f"  All {len(demos)} demos already done, skipping")
            continue

        logger.info(f"  Processing {len(to_process)}/{len(demos)} demos")

        # Split into balanced chunks using episode lengths if available
        if stage_n_procs < 1:
            raise ValueError(f"Worker count must be positive for {stage_name}")
        n_chunks = min(stage_n_procs, len(to_process))
        chunks = _balanced_split(to_process, n_chunks, cfg)
        actual_per_gpu = len(chunks) / max(num_gpus, 1)
        logger.info(f"  Concurrency: {len(chunks)} workers = "
                     f"{actual_per_gpu:.1f}/GPU × {num_gpus} GPUs "
                     f"(configured {stage_n_procs // max(num_gpus,1)}/GPU)")

        backend = "loky"

        # GPU monitoring (only in debug/verbose mode to avoid overhead)
        gpu_samples = []
        _stop_monitor = None
        monitor_thread = None
        if cfg.get("verbose", False) or cfg.get("debug", False):
            import threading
            _stop_monitor = threading.Event()
            def _gpu_monitor():
                while not _stop_monitor.is_set():
                    try:
                        import subprocess
                        out = subprocess.check_output(
                            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                             "--format=csv,noheader,nounits"],
                            timeout=5, text=True
                        ).strip()
                        for line in out.split("\n"):
                            parts = line.split(",")
                            if len(parts) == 2:
                                gpu_samples.append((float(parts[0].strip()), float(parts[1].strip())))
                    except Exception:
                        pass
                    _stop_monitor.wait(10)
            monitor_thread = threading.Thread(target=_gpu_monitor, daemon=True)
            monitor_thread.start()

        t_stage_start = time.time()
        stage_aborted = False
        all_results = []
        MAX_ATTEMPTS = 3

        for attempt in range(1, MAX_ATTEMPTS + 1):
            # On attempts > 1, rebuild chunks from demos that still need
            # processing (check_exists against outputs already on disk). This
            # way each retry only tackles the remainder — progress from the
            # prior attempt (jsonl + real output files) is NOT wasted.
            if attempt > 1:
                remaining = []
                for dp in demos:
                    did = Path(dp).name
                    if did in resume_set:
                        continue
                    if skip_existing and processor_cls.check_exists(dp, cfg=cfg):
                        continue
                    remaining.append(dp)
                if not remaining:
                    logger.info(f"[{stage_name}] All demos completed across prior attempts, done.")
                    break
                logger.info(f"[{stage_name}] Retry {attempt}: {len(remaining)}/{len(to_process)} demos still need processing")
                n_chunks_retry = min(stage_n_procs, len(remaining))
                chunks = _balanced_split(remaining, n_chunks_retry, cfg)

            try:
                all_results = Parallel(n_jobs=len(chunks), backend=backend)(
                    delayed(_process_chunk)(list(chunk), i, stage_name, cfg, log_dir,
                                            visible_devices, bind_gpu=len(chunks) > 1)
                    for i, chunk in enumerate(chunks)
                )
                if attempt > 1:
                    logger.info(f"[{stage_name}] Retry succeeded on attempt {attempt}")
                break  # stage ran without raising
            except Exception as e:
                import traceback
                suffix = f"_attempt{attempt}" if MAX_ATTEMPTS > 1 else ""
                err_file = log_dir / f"stage_error_{stage_name}{suffix}.log"
                with open(err_file, "w") as f:
                    f.write(f"Stage: {stage_name}\n")
                    f.write(f"Attempt: {attempt}/{MAX_ATTEMPTS}\n")
                    f.write(f"Chunks: {len(chunks)}\n")
                    f.write(f"Backend: {backend}\n")
                    f.write("=" * 60 + "\n")
                    traceback.print_exc(file=f)

                if attempt < MAX_ATTEMPTS:
                    logger.warning(f"[{stage_name}] Attempt {attempt}/{MAX_ATTEMPTS} failed: "
                                   f"{type(e).__name__}: {e}")
                    logger.warning(f"[{stage_name}] Traceback in {err_file}. Cleaning up and retrying "
                                   f"with only unprocessed demos...")
                    # Force-kill any surviving workers (they may be in a bad state
                    # that caused the crash — must not inherit into retry)
                    try:
                        from joblib.externals.loky import get_reusable_executor
                        get_reusable_executor().shutdown(wait=True, kill_workers=True)
                    except Exception as ce:
                        logger.warning(f"  Cleanup shutdown failed: {ce}")
                    # Release CUDA memory held by parent so retry workers can
                    # allocate cleanly
                    try:
                        import torch
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    time.sleep(30)  # give driver/OS time to release GPU + CPU resources
                else:
                    logger.error(f"[{stage_name}] FINAL FAILURE after {MAX_ATTEMPTS} attempts: "
                                 f"{type(e).__name__}: {e}")
                    logger.error(f"[{stage_name}] Full traceback written to {err_file}")
                    logger.error(f"[{stage_name}] Downstream stages depend on this output — aborting pipeline.")
                    stage_aborted = True
        t_stage_elapsed = time.time() - t_stage_start

        # Rebuild all_results from the on-disk jsonl files. They are the
        # single source of truth and account for BOTH successful attempts
        # AND partial progress from a crashed attempt (workers write per-demo
        # in real time, so completed demos persist even if the attempt later
        # crashed). This gives an accurate n_ok / n_err in the stage summary.
        import json as _json
        latest = {}
        for jsonl_f in sorted(log_dir.glob(f"worker_*_{stage_name}.jsonl")):
            with jsonl_f.open() as log:
                for line in log:
                    if not line.strip():
                        continue
                    entry = _json.loads(line)
                    previous = latest.get(entry["demo"])
                    if previous is None or entry["time"] > previous["time"]:
                        latest[entry["demo"]] = entry

        # CRITICAL: shut down loky worker pool so next stage starts with FRESH
        # processes. Without this, workers persist and their `import torch` +
        # CUDA_VISIBLE_DEVICES binding leak into the next stage, causing all
        # workers to pile on the GPU they first bound to.
        #
        # Use GRACEFUL shutdown (SIGTERM) — with kill_workers=True (SIGKILL),
        # workers don't get a chance to release CUDA contexts cleanly, and the
        # next stage's workers can hit "CUDA context already exists" / segfault
        # when the driver still holds the old contexts. The short sleep gives
        # the driver time to release GPU memory & contexts before next stage.
        if backend == "loky":
            try:
                from joblib.externals.loky import get_reusable_executor
                get_reusable_executor().shutdown(wait=True)
                time.sleep(3)
            except Exception as e:
                logger.warning(f"  Failed to shutdown loky executor: {e}")

        # Stop GPU monitoring
        if _stop_monitor is not None:
            _stop_monitor.set()
            monitor_thread.join(timeout=2)

        # Tally results (JSONL already written by each worker in real time)
        n_ok = n_err = 0
        total_demo_time = 0
        for entry in latest.values():
            if entry["status"] == "ok":
                n_ok += 1
                total_demo_time += entry["elapsed_s"]
            else:
                n_err += 1

        avg_per_demo = total_demo_time / max(n_ok, 1)
        gpu_stats = ""
        if gpu_samples:
            mems = [s[0] for s in gpu_samples]
            utils = [s[1] for s in gpu_samples]
            gpu_stats = (f" | GPU mem avg={sum(mems)/len(mems):.0f}MB peak={max(mems):.0f}MB"
                         f" | GPU util avg={sum(utils)/len(utils):.1f}% peak={max(utils):.0f}%")
        logger.info(f"  [{stage_name}] {n_ok} ok, {n_err} errors | "
                     f"wall={t_stage_elapsed:.1f}s ({t_stage_elapsed/60:.1f}min) | "
                     f"avg={avg_per_demo:.1f}s/demo{gpu_stats}")

        if stage_aborted or n_err:
            raise RuntimeError(f"Stage {stage_name} failed ({n_err} demo errors); see {log_dir}")

    logger.info(f"\nPipeline complete. Logs: {log_dir}")
