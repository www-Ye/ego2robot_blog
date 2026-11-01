#!/usr/bin/env python3
"""Run the ego2robot pipeline.

Usage:
    # Full pipeline over a dataset (stages come from the config's `mode` list)
    python scripts/run_pipeline.py --config configs/egoverse_mecka.yaml

    # Parallel over demos
    python scripts/run_pipeline.py --config configs/egoverse_mecka.yaml --n-processes 4

    # Single demo, selected stages only (debugging)
    python scripts/run_pipeline.py --demo-dir /path/to/demo --mode action,smoothing

    # Resume a previous run
    python scripts/run_pipeline.py --config configs/egoverse_mecka.yaml --resume-log run_20260411_120000_host
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description="Ego2Robot Pipeline")
    parser.add_argument("--config", help="YAML config file")
    parser.add_argument("--demo-dir", help="Single INPUT demo directory")
    parser.add_argument("--output-dir", default=None,
                        help="Output directory for --demo-dir (default: write in place)")
    parser.add_argument("--mode", default=None, help="Comma-separated stage names; default: the config's stage list")
    parser.add_argument("--n-processes", type=int, default=None, help="Local parallelism")
    parser.add_argument("--depth-model", default=None)
    parser.add_argument("--resume-log", default=None, help="Log dir name to resume from")
    parser.add_argument("--skip-existing", action="store_true", default=None)
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--max-demos", type=int, default=None, help="Max demos to process")
    parser.add_argument("--demo-range", default=None, help="Demo range, e.g. '200-500'")
    parser.add_argument("--stage-n-processes", default=None,
                        help="Per-stage per-GPU parallelism, e.g. 'base_egoverse=4,arm_segmentation=2,hand_inpaint=8'")
    parser.add_argument("--all-robots", action="store_true", default=False,
                        help="Run all robots in robot_pool for each demo instead of one random robot")
    parser.add_argument("--known-intrinsics", action="store_true", default=False,
                        help="Use calibrated camera intrinsics and extrinsics")
    parser.add_argument("--robot", default=None,
                        help="Robot name, e.g. Panda, ARXL5, UR5e")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    from omegaconf import OmegaConf

    # Load config
    if args.config:
        cfg = OmegaConf.load(args.config)
    else:
        cfg = OmegaConf.create({})

    # CLI overrides
    for name in ("depth_model", "skip_existing", "n_processes"):
        value = getattr(args, name)
        if value is not None:
            cfg[name] = value

    if args.mode:
        cfg.mode = args.mode.split(",") if "," in args.mode else args.mode

    if args.resume_log:
        cfg.resume_log = args.resume_log

    if args.max_demos is not None:
        cfg.max_demos = args.max_demos

    if args.demo_range is not None:
        cfg.demo_range = args.demo_range

    if args.verbose:
        cfg.verbose = True

    if args.all_robots:
        cfg.all_robots = True

    if args.known_intrinsics:
        cfg.known_intrinsics = True

    if args.robot is not None:
        cfg.robot = args.robot
        cfg.robot_pool = [args.robot]

    # --stage-n-processes override
    if args.stage_n_processes:
        snp = cfg.get("stage_n_processes", {})
        if not snp:
            snp = {}
        for pair in args.stage_n_processes.split(","):
            k, v = pair.split("=", 1)
            snp[k.strip()] = int(v.strip())
        cfg.stage_n_processes = snp

    if args.demo_dir:
        input_dir = os.path.abspath(args.demo_dir)
        if args.output_dir:
            output_dir = os.path.abspath(args.output_dir)
            # Copy input to output if output doesn't exist
            if not os.path.exists(output_dir):
                import shutil
                logging.info(f"Copying {input_dir} -> {output_dir}")
                shutil.copytree(input_dir, output_dir)
            cfg._demo_dir = output_dir
            logging.info(f"Processing in output dir: {output_dir}")
        else:
            cfg._demo_dir = input_dir
            logging.info(f"Processing in place: {input_dir}")
    else:
        cfg._demo_dir = None

    # Defaults
    cfg.setdefault("depth_model", "da3nested")
    cfg.setdefault("skip_existing", True)
    cfg.setdefault("n_processes", 1)
    cfg.setdefault("da3_model_root",
        os.environ.get("DA3_MODEL_ROOT", "/path/to/depth-anything-3/models"))
    cfg.setdefault("da3_process_res", 504)
    cfg.setdefault("sam3_checkpoint",
        os.environ.get("SAM3_CHECKPOINT", "/path/to/sam3/checkpoints/sam3/sam3.pt"))
    cfg.setdefault("bimanual_setup", "shoulders")
    cfg.setdefault("target_hand", "both")
    cfg.setdefault("constrained_hand", True)
    cfg.setdefault("robot", "Panda")
    cfg.setdefault("gripper", "Robotiq85")
    cfg.setdefault("robot_pool", ["Panda"])
    cfg.setdefault("output_resolution", 240)
    cfg.setdefault("input_resolution", 1080)
    cfg.setdefault("output_resize", True)
    cfg.setdefault("depth_for_overlay", True)
    cfg.setdefault("square", False)
    cfg.setdefault("epic", False)
    cfg.setdefault("debug", False)
    cfg.setdefault("verbose", False)
    cfg.setdefault("render", True)
    cfg.setdefault("log_root", "logs")
    cfg.setdefault("chunk_size", 1000)
    cfg.setdefault("processed_data_root_dir", ".")
    cfg.setdefault("data_root_dir", ".")
    cfg.setdefault("demo_name", "")
    cfg.setdefault("camera_intrinsics", "")
    cfg.setdefault("camera_extrinsics", "")
    cfg.setdefault("known_intrinsics", False)

    # Set CUDA
    # (CUDA_VISIBLE_DEVICES is respected as-is; set it in the shell to restrict GPUs,
    #  e.g. `CUDA_VISIBLE_DEVICES=3 python scripts/run_pipeline.py ...`)

    from ego2robot.pipeline import run_parallel
    run_parallel(cfg)


if __name__ == "__main__":
    main()
