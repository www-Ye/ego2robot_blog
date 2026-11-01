#!/usr/bin/env python3
"""Pre-split long videos into segments for pipeline processing.

For videos longer than max_segment_sec, uses VLM to find natural cut points
and splits into separate demo directories. Short videos are copied as-is.

Usage:
  python scripts/presplit_video.py \
      --input /path/to/episode_000000.mp4 \
      --output_root /path/to/data_root \
      --max_segment_sec 60
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ego2robot.processors.subtask_processor import _parse_json_safe


def get_video_info(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, n, n / fps


PRESPLIT_PROMPT = """You are watching a manipulation video ({duration:.1f}s).
Split it into segments of at most {max_sec}s each. Cut at natural pauses between actions.
Each segment must be at least {min_sec}s long.

Output ONLY a JSON array of cut points (seconds):
[{{"start_time":0.0,"end_time":55.0}}, {{"start_time":55.0,"end_time":110.0}}, ...]"""


def presplit(args):
    fps, n_frames, duration = get_video_info(args.input)
    print(f"Video: {duration:.1f}s, {n_frames} frames, {fps:.0f}fps")

    os.makedirs(args.output_root, exist_ok=True)

    if duration <= args.max_segment_sec:
        out_dir = os.path.join(args.output_root, "0")
        os.makedirs(out_dir, exist_ok=True)
        shutil.copyfile(args.input, os.path.join(out_dir, "input.mp4"))
        with open(os.path.join(out_dir, "segment_info.json"), "w") as f:
            json.dump({"parent_video": os.path.basename(args.input), "segment_index": 0}, f)
        print(f"Short video ({duration:.1f}s <= {args.max_segment_sec}s), no split needed -> {out_dir}")
        return

    api_key = os.environ.get("DASHSCOPE_API_KEY")
    model = args.model

    prompt = PRESPLIT_PROMPT.format(
        duration=duration,
        max_sec=args.max_segment_sec,
        min_sec=args.min_segment_sec,
    )

    from ego2robot.processors.subtask_processor import _call_vlm
    resp = _call_vlm(str(args.input), prompt, api_key, model)
    segments = _parse_json_safe(resp) if resp else None

    if not segments:
        print("VLM failed, falling back to uniform split")
        segments = []
        t = 0.0
        while t < duration:
            end = min(t + args.max_segment_sec, duration)
            segments.append({"start_time": t, "end_time": end})
            t = end

    print(f"Split into {len(segments)} segments:")
    for i, seg in enumerate(segments):
        s, e = seg["start_time"], seg["end_time"]
        sf, ef = int(s * fps), min(int(e * fps), n_frames)
        print(f"  [{i}] {s:.1f}-{e:.1f}s ({ef-sf} frames)")

        out_dir = os.path.join(args.output_root, str(i))
        os.makedirs(out_dir, exist_ok=True)
        out_video = os.path.join(out_dir, "input.mp4")

        subprocess.run([
            "ffmpeg", "-y", "-i", str(args.input),
            "-ss", str(s), "-to", str(e),
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", out_video,
        ], capture_output=True, timeout=120, check=True)

        info = {"parent_video": os.path.basename(args.input),
                "segment_index": i, "start_time": s, "end_time": e,
                "start_frame": sf, "end_frame": ef}
        with open(os.path.join(out_dir, "segment_info.json"), "w") as f:
            json.dump(info, f, indent=2)

    print(f"\nDone: {len(segments)} segments -> {args.output_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input video path")
    parser.add_argument("--output_root", required=True, help="Output data root")
    parser.add_argument("--max_segment_sec", type=float, default=60.0)
    parser.add_argument("--min_segment_sec", type=float, default=15.0)
    parser.add_argument("--model", default="qwen3.6-plus")
    args = parser.parse_args()
    presplit(args)
