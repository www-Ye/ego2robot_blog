#!/usr/bin/env bash
# Presplit raw videos and create subtask annotations (remote VLM opt-in required).
# Usage: bash scripts/batch_ego2r_prepare.sh INPUT_DIR OUTPUT_SPLIT_DIR
set -euo pipefail

INPUT_DIR=${1:?Provide INPUT_DIR and OUTPUT_SPLIT_DIR}
SPLIT_DIR=${2:?Provide OUTPUT_SPLIT_DIR}
PROJECT_DIR=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"

"${PYTHON:-python3}" - "$INPUT_DIR" "$SPLIT_DIR" "$PROJECT_DIR" <<'PY'
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from omegaconf import OmegaConf
from ego2robot.processors.subtask_processor import _require_remote_vlm

source, output, project = map(lambda p: Path(p).resolve(), sys.argv[1:])
videos = sorted(source.glob("episode_*.mp4"))
if not videos:
    raise FileNotFoundError(f"No episode_*.mp4 videos in {source}")
_require_remote_vlm(os.environ.get("DASHSCOPE_API_KEY"))
config_path = Path(os.environ.get("CONFIG", "configs/arx.yaml"))
if not config_path.is_absolute():
    config_path = project / config_path
cfg = OmegaConf.load(config_path)
output.mkdir(parents=True, exist_ok=True)
next_index = 1 + max((int(p.name) for p in output.iterdir() if p.name.isdigit()), default=-1)
for video in videos:
    with tempfile.TemporaryDirectory(prefix=".presplit_", dir=output) as temporary:
        subprocess.run([
            sys.executable, str(project / "scripts/presplit_video.py"),
            "--input", str(video), "--output_root", temporary,
            "--max_segment_sec", os.environ.get("MAX_SEGMENT_SEC", "60"),
        ], check=True)
        for segment in sorted(Path(temporary).iterdir(), key=lambda p: int(p.name)):
            shutil.move(str(segment), str(output / str(next_index)))
            next_index += 1

cfg.data_root_dir = str(output)
cfg.processed_data_root_dir = str(output)
cfg.demo_name = ""
prepared_config = output / "pipeline_config.yaml"
OmegaConf.save(cfg, prepared_config)
subprocess.run([
    sys.executable, str(project / "scripts/run_pipeline.py"),
    "--config", str(prepared_config), "--mode", "subtask",
], check=True, cwd=project)
print(f"Prepared {len(videos)} videos. Config: {prepared_config}")
PY
