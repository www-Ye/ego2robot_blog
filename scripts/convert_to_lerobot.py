#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert ego2robot pipeline output to LeRobot v2 format.

Works for any dataset the pipeline produces (egoverse / egodex / vitra / arx) --
they all share the same on-disk layout below.

Reads training_data_{Robot}_{setup}.npz + video_overlay_{Robot}_{setup}.mp4
and writes a LeRobot v2 dataset.

Data layout expected under data_root/:
  {demo_id}/training_data_{Robot}_{setup}.npz
  {demo_id}/video_overlay_{Robot}_{setup}.mp4
  {demo_id}/cam_extrinsics.npz
  {demo_id}/cam_intrinsics.json       (optional)
  {demo_id}/info.json                 (optional, task text)

Usage
-----
# Single robot, single machine:
  python convert_to_lerobot.py \\
      --data_root /path/to/pipeline_output/<dataset> \\
      --output    /path/to/lerobot_out \\
      --dataset_name <dataset>_Panda \\
      --robot Panda --workers 32

# All robots (one LeRobot dataset per robot, under --output/<robot>/):
  python convert_to_lerobot.py \\
      --data_root /path/to/pipeline_output/<dataset> \\
      --output    /path/to/lerobot_out \\
      --dataset_name <dataset> \\
      --workers 32

# Two-phase multi-node (phase 1 on N nodes, phase 2 on 1 node):
  python convert_to_lerobot.py --stage chunks --data_root ... --output ... --dataset_name ...
  python convert_to_lerobot.py --stage merge  --data_root ... --output ... --dataset_name ...

# Dry-run (count episodes without writing):
  python convert_to_lerobot.py --data_root ... --robot Panda --dry_run
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
N_JOINTS_MAX  = 7
N_GRIPPER_MAX = 8
CHUNK_SIZE    = 1000

ALL_ROBOTS = [
    "AlohaAgilex", "ARXL5", "FR3", "IIWA", "Jaco", "Kinova3", "Panda",
    "Piper", "Sawyer", "UR10e", "UR5e", "ViperX", "WidowX", "xArm7", "YAM",
]


# ──────────────────────────────────────────────────────────────────────────────
# Multi-node helpers
# ──────────────────────────────────────────────────────────────────────────────
def _detect_rank_worldsize() -> tuple:
    pairs = [
        ("RANK",                    "WORLD_SIZE"),
        ("NODE_RANK",               "NNODES"),
        ("SLURM_NODEID",            "SLURM_NNODES"),
        ("SLURM_PROCID",            "SLURM_NPROCS"),
        ("OMPI_COMM_WORLD_RANK",    "OMPI_COMM_WORLD_SIZE"),
        ("PMI_RANK",                "PMI_SIZE"),
    ]
    for rank_env, size_env in pairs:
        if rank_env in os.environ and size_env in os.environ:
            try:
                r = int(os.environ[rank_env])
                s = int(os.environ[size_env])
                if s > 0 and 0 <= r < s:
                    return r, s
            except ValueError:
                continue
    return 0, 1


# ──────────────────────────────────────────────────────────────────────────────
# Feature schema
# ──────────────────────────────────────────────────────────────────────────────
def build_features(H: int, W: int) -> dict:
    feats: dict = {
        "observation.ego_view": {
            "dtype": "video",
            "shape": (H, W, 3),
            "names": ["height", "width", "rgb"],
        },
    }

    for side in ("left", "right"):
        feats.update({
            f"observation.state_pos_{side}":          {"dtype": "float32", "shape": (3,)},
            f"observation.state_orixyzw_{side}":      {"dtype": "float32", "shape": (4,)},
            f"observation.state_joints_{side}":       {"dtype": "float32", "shape": (N_JOINTS_MAX,)},
            f"observation.state_joints_mask_{side}":  {"dtype": "bool",    "shape": (N_JOINTS_MAX,)},
            f"observation.state_gripper_{side}":      {"dtype": "float32", "shape": (N_GRIPPER_MAX,)},
            f"observation.state_gripper_mask_{side}": {"dtype": "bool",    "shape": (N_GRIPPER_MAX,)},
            f"observation.gripper_{side}":            {"dtype": "float32", "shape": (1,)},
            f"observation.gripper_width_{side}":      {"dtype": "float32", "shape": (1,)},
            f"observation.base_pos_{side}":           {"dtype": "float32", "shape": (3,)},
            f"observation.base_ori_{side}":           {"dtype": "float32", "shape": (4,)},
            f"observation.tracking_error_{side}":     {"dtype": "float32", "shape": (1,)},
            f"observation.valid_{side}":              {"dtype": "bool",    "shape": (1,)},
            f"observation.target_pos_{side}":         {"dtype": "float32", "shape": (3,)},
            f"observation.target_orixyzw_{side}":     {"dtype": "float32", "shape": (4,)},

            f"action.actual_pos_{side}":              {"dtype": "float32", "shape": (3,)},
            f"action.actual_orixyzw_{side}":          {"dtype": "float32", "shape": (4,)},
            f"action.actual_joints_{side}":           {"dtype": "float32", "shape": (N_JOINTS_MAX,)},
            f"action.actual_gripper_{side}":          {"dtype": "float32", "shape": (N_GRIPPER_MAX,)},
            f"action.target_pos_{side}":              {"dtype": "float32", "shape": (3,)},
            f"action.target_orixyzw_{side}":          {"dtype": "float32", "shape": (4,)},
            f"action.gripper_{side}":                 {"dtype": "float32", "shape": (1,)},
            f"action.gripper_width_{side}":           {"dtype": "float32", "shape": (1,)},
        })

    feats.update({
        "observation.valid":               {"dtype": "bool",    "shape": (1,)},
        "observation.hand_detected_left":  {"dtype": "bool",    "shape": (1,)},
        "observation.hand_detected_right": {"dtype": "bool",    "shape": (1,)},
    })

    feats.update({
        "observation.cam_extrinsics.R_w2c": {"dtype": "float32", "shape": (9,)},
        "observation.cam_extrinsics.t_w2c": {"dtype": "float32", "shape": (3,)},
        "observation.cam_intrinsics":        {"dtype": "float32", "shape": (9,)},
        "action.cam_extrinsics.R_w2c":       {"dtype": "float32", "shape": (9,)},
        "action.cam_extrinsics.t_w2c":       {"dtype": "float32", "shape": (3,)},
    })

    return feats


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def shift_action(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return arr
    shifted = np.empty_like(arr)
    shifted[:-1] = arr[1:]
    shifted[-1]  = arr[-1]
    return shifted


def pad_array(arr: np.ndarray, max_dim: int) -> Tuple[np.ndarray, np.ndarray]:
    T = arr.shape[0]
    d = arr.shape[1] if arr.ndim > 1 else 1
    padded = np.zeros((T, max_dim), dtype=np.float32)
    padded[:, :min(d, max_dim)] = arr[:, :min(d, max_dim)] if arr.ndim > 1 else arr.reshape(-1, 1)
    mask = np.zeros(max_dim, dtype=bool)
    mask[:min(d, max_dim)] = True
    return padded, mask


def _find_bin(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    candidate = os.path.join(os.path.dirname(sys.executable), name)
    if os.path.exists(candidate):
        return candidate
    base = os.path.normpath(os.path.join(os.path.dirname(sys.executable), "../.."))
    for env in ("ego2robot",):
        p = os.path.join(base, env, "bin", name)
        if os.path.exists(p):
            return p
    return name


def _ffprobe_dims(video_path: str) -> Tuple[int, int, float]:
    cmd = [
        _find_bin("ffprobe"), "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate",
        "-of", "csv=p=0",
        video_path,
    ]
    out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=30).decode().strip()
    parts = out.split(",")
    W, H = int(parts[0]), int(parts[1])
    num, den = parts[2].split("/")
    fps = float(num) / float(den)
    return H, W, fps


def _ffmpeg_read_frames(video_path: str, H: int, W: int) -> np.ndarray:
    cmd = [
        _find_bin("ffmpeg"), "-loglevel", "error",
        "-i", video_path,
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        raw, _ = proc.communicate(timeout=300)
    except subprocess.TimeoutExpired:
        proc.kill(); proc.communicate()
        raise RuntimeError(f"ffmpeg timeout: {video_path}")
    if proc.returncode:
        raise RuntimeError(f"ffmpeg decode failed with exit code {proc.returncode}: {video_path}")
    n_bytes = len(raw)
    frame_bytes = H * W * 3
    if frame_bytes == 0 or n_bytes % frame_bytes != 0:
        raise RuntimeError(
            f"ffmpeg returned {n_bytes} bytes for {video_path} "
            f"(expected multiple of {frame_bytes})"
        )
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, H, W, 3).copy()


def _load_cam(episode_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, float]:
    int_path = episode_dir / "cam_intrinsics.json"
    ext_path = episode_dir / "cam_extrinsics.npz"

    K_flat9 = np.eye(3, dtype=np.float32).reshape(9)
    H = W = 0
    fps = 30.0

    if int_path.exists():
        with open(int_path) as f:
            int_data = json.load(f)
        params = int_data.get("left", int_data)
        fx, fy = params["fx"], params["fy"]
        cx, cy = params["cx"], params["cy"]
        K_flat9 = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32).reshape(9)
        H = int(params.get("new_h", params.get("height", 0)))
        W = int(params.get("new_w", params.get("width",  0)))
        fps = float(params.get("fps", 30))

    R_w2c_seq = t_w2c_seq = None
    if ext_path.exists():
        ext = np.load(ext_path)
        R_w2c_seq = ext["R_w2c"].reshape(-1, 9).astype(np.float32)
        t_w2c_seq = ext["t_w2c"].astype(np.float32)

    return K_flat9, R_w2c_seq, t_w2c_seq, H, W, fps


def _probe_dataset_fps(ep_dirs: List[str], n: int = 10) -> int:
    from collections import Counter
    fps_vals = []
    for ep_dir in ep_dirs[:n]:
        int_path = Path(ep_dir) / "cam_intrinsics.json"
        if int_path.exists():
            try:
                d = json.load(open(int_path))
                fps_vals.append(float(d.get("left", d).get("fps", 30)))
            except Exception:
                pass
    if not fps_vals:
        return 30
    rounded = [int(round(f)) for f in fps_vals]
    fps_int = Counter(rounded).most_common(1)[0][0]
    print(f"[convert] fps probe ({len(fps_vals)} eps): "
          f"raw={[round(f, 2) for f in fps_vals[:5]]}{'...' if len(fps_vals) > 5 else ''} "
          f"→ dataset_fps={fps_int}")
    return fps_int


# ──────────────────────────────────────────────────────────────────────────────
# Single-episode processor
# ──────────────────────────────────────────────────────────────────────────────
def _process_one_episode(
    ep_dir: str,
    robot: str,
    setup: str,
    invalid_threshold: float,
    dry_run: bool,
) -> dict:
    ep_path   = Path(ep_dir)
    npz_path  = ep_path / f"training_data_{robot}_{setup}.npz"
    video_path = ep_path / f"video_overlay_{robot}_{setup}.mp4"

    if not npz_path.exists():
        return {"_skip": "no_npz"}
    if not video_path.exists():
        return {"_skip": "no_video"}

    try:
        td = np.load(str(npz_path), allow_pickle=True)
    except Exception as e:
        print(f"[convert] SKIP {ep_path.name}/{robot}: npz load error: {e}")
        return {"_skip": "npz_load_error"}

    npz_len = len(td["valid"])

    valid = td["valid"].astype(bool)
    invalid_ratio = float((~valid).sum()) / max(npz_len, 1)
    if invalid_ratio >= invalid_threshold:
        return {"_skip": "invalid_ratio"}

    if dry_run:
        return {"ep_dir": ep_dir, "robot": robot, "n_frames": npz_len,
                "n_valid": int(valid.sum()), "dry_run": True}

    K_flat9, R_w2c_seq, t_w2c_seq, H, W, fps = _load_cam(ep_path)
    if H == 0 or W == 0:
        try:
            H, W, _ = _ffprobe_dims(str(video_path))
        except Exception as e:
            print(f"[convert] SKIP {ep_path.name}/{robot}: video dims error: {e}")
            return {"_skip": "dims_error"}

    try:
        frames = _ffmpeg_read_frames(str(video_path), H, W)
    except Exception as e:
        print(f"[convert] SKIP {ep_path.name}/{robot}: video decode error: {e}")
        return {"_skip": "decode_error"}

    T_video = len(frames)
    T = npz_len
    if T_video != npz_len:
        raise ValueError(f"{ep_path.name}/{robot}: video has {T_video} frames but annotations have {npz_len}")
    if T == 0:
        return {"_skip": "empty"}
    frames = frames[:T]

    # The renderer may retain a non-contiguous subset of source-video frames.
    from ego2robot.utils.frame_utils import source_frame_indices
    source_indices = source_frame_indices(td, ep_path, setup)
    if R_w2c_seq is not None and t_w2c_seq is not None:
        if len(R_w2c_seq) == len(t_w2c_seq) == 1:
            R_w2c = np.repeat(R_w2c_seq, T, axis=0)
            t_w2c = np.repeat(t_w2c_seq, T, axis=0)
        else:
            R_w2c = R_w2c_seq[source_indices]
            t_w2c = t_w2c_seq[source_indices]
    else:
        raise FileNotFoundError(f"Missing camera extrinsics for {ep_path.name}")

    act_R_w2c = shift_action(R_w2c)
    act_t_w2c = shift_action(t_w2c)

    def _get(key, default_shape):
        if key in td.files:
            arr = td[key]
            arr = arr[:T] if len(arr) >= T else np.concatenate(
                [arr, np.tile(arr[-1:], (T - len(arr),) + (1,) * (arr.ndim - 1))], 0)
            return arr[:T].astype(np.float32)
        return np.zeros((T,) + default_shape, dtype=np.float32)

    def _bool(key):
        if key in td.files:
            arr = td[key].astype(bool)
            return arr[:T] if len(arr) >= T else np.concatenate(
                [arr, np.zeros(T - len(arr), dtype=bool)])
        return np.zeros(T, dtype=bool)

    # Observations
    obs_joints_l, joints_mask_l = pad_array(_get("actual_joints_left",  (1,)), N_JOINTS_MAX)
    obs_joints_r, joints_mask_r = pad_array(_get("actual_joints_right", (1,)), N_JOINTS_MAX)

    gripper_l = _get("actual_gripper_left",  (1,))
    gripper_r = _get("actual_gripper_right", (1,))
    if gripper_l.ndim == 1: gripper_l = gripper_l.reshape(-1, 1)
    if gripper_r.ndim == 1: gripper_r = gripper_r.reshape(-1, 1)
    obs_gripper_l, gripper_mask_l = pad_array(gripper_l, N_GRIPPER_MAX)
    obs_gripper_r, gripper_mask_r = pad_array(gripper_r, N_GRIPPER_MAX)

    state_pos_l   = _get("actual_pos_left",      (3,))
    state_ori_l   = _get("actual_orixyzw_left",  (4,))
    state_pos_r   = _get("actual_pos_right",     (3,))
    state_ori_r   = _get("actual_orixyzw_right", (4,))
    base_pos_l    = _get("base_pos_left",        (3,))
    base_ori_l    = _get("base_ori_left",        (4,))
    base_pos_r    = _get("base_pos_right",       (3,))
    base_ori_r    = _get("base_ori_right",       (4,))
    track_err_l   = _get("tracking_error_left",  (1,))
    track_err_r   = _get("tracking_error_right", (1,))
    target_pos_l  = _get("action_pos_left",      (3,))
    target_ori_l  = _get("action_orixyzw_left",  (4,))
    target_pos_r  = _get("action_pos_right",     (3,))
    target_ori_r  = _get("action_orixyzw_right", (4,))
    grip_cmd_l    = _get("action_gripper_left",  (1,)).reshape(-1, 1)
    grip_cmd_r    = _get("action_gripper_right", (1,)).reshape(-1, 1)
    grip_width_l  = _get("gripper_width_left",   (1,)).reshape(-1, 1)
    grip_width_r  = _get("gripper_width_right",  (1,)).reshape(-1, 1)

    valid_t        = valid[:T]
    valid_left_t   = _bool("valid_left")
    valid_right_t  = _bool("valid_right")
    hand_det_l     = _bool("hand_detected_left")
    hand_det_r     = _bool("hand_detected_right")

    # Actions (next-step shift)
    act_pos_l     = shift_action(state_pos_l)
    act_ori_l     = shift_action(state_ori_l)
    act_jnt_l     = shift_action(obs_joints_l)
    act_grp_l     = shift_action(obs_gripper_l)
    act_pos_r     = shift_action(state_pos_r)
    act_ori_r     = shift_action(state_ori_r)
    act_jnt_r     = shift_action(obs_joints_r)
    act_grp_r     = shift_action(obs_gripper_r)
    act_tgt_pos_l = shift_action(target_pos_l)
    act_tgt_ori_l = shift_action(target_ori_l)
    act_tgt_pos_r = shift_action(target_pos_r)
    act_tgt_ori_r = shift_action(target_ori_r)
    act_grip_l    = shift_action(grip_cmd_l)
    act_width_l   = shift_action(grip_width_l)
    act_grip_r    = shift_action(grip_cmd_r)
    act_width_r   = shift_action(grip_width_r)

    task_text = "unknown_task"
    info_data: dict = {}
    info_path = ep_path / "info.json"
    if info_path.exists():
        try:
            with open(info_path) as f:
                info_data = json.load(f)
            task_text = info_data.get("text", task_text)
        except Exception:
            pass

    frame_records = []
    for i in range(T):
        rec = {
            "observation.ego_view": frames[i],

            "observation.state_pos_left":          state_pos_l[i],
            "observation.state_orixyzw_left":      state_ori_l[i],
            "observation.state_joints_left":       obs_joints_l[i],
            "observation.state_joints_mask_left":  joints_mask_l,
            "observation.state_gripper_left":      obs_gripper_l[i],
            "observation.state_gripper_mask_left": gripper_mask_l,
            "observation.gripper_left":            grip_cmd_l[i],
            "observation.gripper_width_left":      grip_width_l[i],
            "observation.base_pos_left":           base_pos_l[i],
            "observation.base_ori_left":           base_ori_l[i],
            "observation.tracking_error_left":     np.array([track_err_l[i]], dtype=np.float32),
            "observation.valid_left":              np.array([valid_left_t[i]], dtype=bool),
            "observation.target_pos_left":         target_pos_l[i],
            "observation.target_orixyzw_left":     target_ori_l[i],

            "observation.state_pos_right":          state_pos_r[i],
            "observation.state_orixyzw_right":      state_ori_r[i],
            "observation.state_joints_right":       obs_joints_r[i],
            "observation.state_joints_mask_right":  joints_mask_r,
            "observation.state_gripper_right":      obs_gripper_r[i],
            "observation.state_gripper_mask_right": gripper_mask_r,
            "observation.gripper_right":            grip_cmd_r[i],
            "observation.gripper_width_right":      grip_width_r[i],
            "observation.base_pos_right":           base_pos_r[i],
            "observation.base_ori_right":           base_ori_r[i],
            "observation.tracking_error_right":     np.array([track_err_r[i]], dtype=np.float32),
            "observation.valid_right":              np.array([valid_right_t[i]], dtype=bool),
            "observation.target_pos_right":         target_pos_r[i],
            "observation.target_orixyzw_right":     target_ori_r[i],

            "action.actual_pos_left":      act_pos_l[i],
            "action.actual_orixyzw_left":  act_ori_l[i],
            "action.actual_joints_left":   act_jnt_l[i],
            "action.actual_gripper_left":  act_grp_l[i],
            "action.actual_pos_right":     act_pos_r[i],
            "action.actual_orixyzw_right": act_ori_r[i],
            "action.actual_joints_right":  act_jnt_r[i],
            "action.actual_gripper_right": act_grp_r[i],
            "action.target_pos_left":      act_tgt_pos_l[i],
            "action.target_orixyzw_left":  act_tgt_ori_l[i],
            "action.target_pos_right":     act_tgt_pos_r[i],
            "action.target_orixyzw_right": act_tgt_ori_r[i],
            "action.gripper_left":         act_grip_l[i],
            "action.gripper_width_left":   act_width_l[i],
            "action.gripper_right":        act_grip_r[i],
            "action.gripper_width_right":  act_width_r[i],

            "observation.valid":               np.array([valid_t[i]],    dtype=bool),
            "observation.hand_detected_left":  np.array([hand_det_l[i]], dtype=bool),
            "observation.hand_detected_right": np.array([hand_det_r[i]], dtype=bool),

            "observation.cam_extrinsics.R_w2c": R_w2c[i],
            "observation.cam_extrinsics.t_w2c": t_w2c[i],
            "observation.cam_intrinsics":        K_flat9,
            "action.cam_extrinsics.R_w2c":       act_R_w2c[i],
            "action.cam_extrinsics.t_w2c":       act_t_w2c[i],
        }
        frame_records.append(rec)

    invalids = np.where(~valid_t)[0].tolist()
    return {
        "ep_dir":        ep_dir,
        "robot":         robot,
        "n_frames":      T,
        "n_valid":       int(valid_t.sum()),
        "fps":           fps,
        "H":             H,
        "W":             W,
        "task_text":     task_text,
        "frame_records": frame_records,
        "invalids":      invalids,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Chunk worker
# ──────────────────────────────────────────────────────────────────────────────
def _worker_chunk(
    chunk_idx: int,
    ep_dirs: List[str],
    robot: str,
    setup: str,
    output_root: str,
    dataset_name: str,
    invalid_threshold: float,
    dry_run: bool,
    chunk_size: int,
    dataset_fps: int,
    resume: bool = False,
) -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    chunk_out = os.path.join(output_root, dataset_name, f"_tmp_{robot}_{chunk_idx:04d}")

    _stats_p = os.path.join(chunk_out, "meta", "_chunk_stats.json")
    if resume and os.path.exists(_stats_p):
        saved = json.load(open(_stats_p))
        if saved.get("error_count", 0):
            raise RuntimeError(f"Chunk {chunk_idx} contains conversion errors; rerun without resume")
        print(f"[chunk {chunk_idx:04d}] {robot}: already done "
              f"({saved.get('n_written', '?')} eps), skipping")
        return {"chunk_idx": chunk_idx, "chunk_out": chunk_out,
                "meta_list": [], "exclusion_frames": [],
                "total_frames":   saved.get("total_frames",   0),
                "invalid_frames": saved.get("invalid_frames", 0),
                "skip_by_reason": saved.get("skip_by_reason", {}),
                "error_count":    saved.get("error_count",    0)}

    if os.path.exists(chunk_out):
        shutil.rmtree(chunk_out)

    dataset = None
    local_ep_idx = 0
    meta_list = []
    exclusion_frames = []
    skip_by_reason: dict = {}
    error_count = 0
    total_frames = 0
    invalid_frames = 0

    for ep_dir in ep_dirs:
        try:
            result = _process_one_episode(ep_dir, robot, setup, invalid_threshold, dry_run)
        except Exception as e:
            print(f"[chunk {chunk_idx:04d}] ERROR {ep_dir}/{robot}: {e}")
            error_count += 1
            continue

        if "_skip" in result:
            reason = result["_skip"]
            skip_by_reason[reason] = skip_by_reason.get(reason, 0) + 1
            continue

        if dry_run:
            meta_list.append({"fid_original": Path(ep_dir).name,
                               "source_ep_dir": Path(ep_dir).name, "robot": robot,
                               "n_frames": result["n_frames"], "n_valid": result["n_valid"]})
            local_ep_idx += 1
            total_frames  += result["n_frames"]
            invalid_frames += result["n_frames"] - result["n_valid"]
            continue

        if dataset is None:
            H, W = result["H"], result["W"]
            feats = build_features(H, W)
            dataset = LeRobotDataset.create(
                repo_id=f"{dataset_name}_chunk_{chunk_idx:04d}",
                fps=dataset_fps,
                root=chunk_out,
                features=feats,
            )

        write_ok = True
        try:
            for rec in result["frame_records"]:
                dataset.add_frame(rec, task=result["task_text"])
            dataset.save_episode()
        except Exception as e:
            print(f"[chunk {chunk_idx:04d}] ERROR write {Path(ep_dir).name}/{robot}: {e}")
            try:
                dataset.clear_episode_buffer()
            except Exception:
                pass
            error_count += 1
            write_ok = False

        if not write_ok:
            continue

        for fidx in result["invalids"]:
            exclusion_frames.append((local_ep_idx, fidx))

        meta_list.append({
            "fid_original": Path(ep_dir).name,
            "source_ep_dir": Path(ep_dir).name,
            "robot":  robot,
            "text": result["task_text"],
        })
        local_ep_idx += 1
        total_frames  += result["n_frames"]
        invalid_frames += result["n_frames"] - result["n_valid"]

    if not dry_run and os.path.exists(chunk_out):
        _mdir = os.path.join(chunk_out, "meta")
        os.makedirs(_mdir, exist_ok=True)
        if meta_list:
            with open(os.path.join(_mdir, "source_mapping.jsonl"), "w") as f:
                for m in meta_list:
                    f.write(json.dumps(m, ensure_ascii=False) + "\n")
        if exclusion_frames:
            with open(os.path.join(_mdir, "_exclude_frames.pkl"), "wb") as f:
                pickle.dump(exclusion_frames, f)
        with open(os.path.join(_mdir, "_chunk_stats.json"), "w") as f:
            json.dump({"n_written": local_ep_idx, "n_input": len(ep_dirs),
                       "total_frames": total_frames, "invalid_frames": invalid_frames,
                       "skip_by_reason": skip_by_reason, "error_count": error_count}, f)

    if error_count:
        raise RuntimeError(f"Chunk {chunk_idx}/{robot}: {error_count} conversion errors; partial output retained")
    return {
        "chunk_idx":       chunk_idx,
        "chunk_out":       chunk_out,
        "meta_list":       meta_list,
        "exclusion_frames":exclusion_frames,
        "total_frames":    total_frames,
        "invalid_frames":  invalid_frames,
        "skip_by_reason":  skip_by_reason,
        "error_count":     error_count,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Merge
# ──────────────────────────────────────────────────────────────────────────────
def _merge_chunks(
    chunk_results: List[dict],
    target_dir: str,
    global_meta: List[dict] = None,
) -> None:
    os.makedirs(target_dir, exist_ok=True)
    meta_dir = os.path.join(target_dir, "meta")
    os.makedirs(meta_dir, exist_ok=True)

    infos, all_tasks, all_episodes = [], [], []
    ep_offset_map: dict = {}
    step_offset_map: dict = {}
    task_str_to_global_idx: Dict[str, int] = {}
    chunk_task_remap: Dict[str, Dict[int, int]] = {}

    total_eps = total_steps = 0

    valid_chunks = [
        r["chunk_out"] for r in chunk_results
        if r.get("chunk_out") and
           all(os.path.exists(os.path.join(r["chunk_out"], "meta", fn))
               for fn in ("info.json", "tasks.jsonl", "episodes.jsonl"))
    ]

    if global_meta is None:
        global_meta = []
        for d in valid_chunks:
            src_p = os.path.join(d, "meta", "source_mapping.jsonl")
            eps_p = os.path.join(d, "meta", "episodes.jsonl")
            n_eps = sum(1 for _ in open(eps_p)) if os.path.exists(eps_p) else 0
            entries = []
            if os.path.exists(src_p):
                with open(src_p) as fh:
                    for line in fh:
                        entry = json.loads(line)
                        entry.pop("episode_index", None)
                        entries.append(entry)
            while len(entries) < n_eps:
                entries.append({})
            global_meta.extend(entries[:n_eps])

    for d in valid_chunks:
        tasks_p = os.path.join(d, "meta", "tasks.jsonl")
        chunk_tasks = [json.loads(l) for l in open(tasks_p)]
        local_to_global: Dict[int, int] = {}
        for t in chunk_tasks:
            task_str = t.get("task", "")
            local_idx = int(t.get("task_index", 0))
            if task_str not in task_str_to_global_idx:
                task_str_to_global_idx[task_str] = len(all_tasks)
                all_tasks.append({"task_index": len(all_tasks), "task": task_str})
            local_to_global[local_idx] = task_str_to_global_idx[task_str]
        chunk_task_remap[d] = local_to_global

    for d in valid_chunks:
        info  = json.load(open(os.path.join(d, "meta", "info.json")))
        eps   = [json.loads(l) for l in open(os.path.join(d, "meta", "episodes.jsonl"))]
        infos.append(info)
        ep_offset_map[d]   = total_eps
        step_offset_map[d] = total_steps
        for e in eps:
            ne = copy.deepcopy(e)
            ne["episode_index"] = len(all_episodes)
            gidx = len(all_episodes)
            if gidx < len(global_meta):
                for k, v in global_meta[gidx].items():
                    if k != "episode_index":
                        ne[k] = v
            all_episodes.append(ne)
        total_eps   += len(eps)
        total_steps += sum(e.get("length", 0) for e in eps)

    if not infos:
        print("[merge] No valid chunks to merge.")
        return

    base_info = copy.deepcopy(infos[0])
    base_info.update({
        "total_episodes": total_eps,
        "total_frames":   total_steps,
        "total_tasks":    len(all_tasks),
        "total_videos":   total_eps * len([k for k, v in infos[0].get("features", {}).items()
                                           if v.get("dtype") == "video"]),
        "total_chunks":   (total_eps + CHUNK_SIZE - 1) // CHUNK_SIZE,
        "splits":         {"train": f"0:{total_eps}"},
    })
    json.dump(base_info, open(os.path.join(meta_dir, "info.json"), "w"), indent=2)
    with open(os.path.join(meta_dir, "tasks.jsonl"), "w") as f:
        for t in all_tasks:
            f.write(json.dumps(t) + "\n")
    with open(os.path.join(meta_dir, "episodes.jsonl"), "w") as f:
        for e in all_episodes:
            f.write(json.dumps(e) + "\n")

    src_map_path = os.path.join(meta_dir, "source_mapping.jsonl")
    with open(src_map_path, "w") as f:
        for gidx, m in enumerate(global_meta):
            entry = {"episode_index": gidx}
            entry.update(m)
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    video_keys = [k for k, v in base_info.get("features", {}).items()
                  if v.get("dtype") == "video"]

    for d in tqdm(valid_chunks, desc="Merging chunks"):
        ep_off   = ep_offset_map[d]
        step_off = step_offset_map[d]
        task_remap = chunk_task_remap[d]
        n_chunk_eps = sum(1 for _ in open(os.path.join(d, "meta", "episodes.jsonl")))

        for local_ep in range(n_chunk_eps):
            src_chunk = local_ep // CHUNK_SIZE
            src_parquet = os.path.join(d, "data", f"chunk-{src_chunk:03d}",
                                       f"episode_{local_ep:06d}.parquet")
            if os.path.exists(src_parquet):
                df = pd.read_parquet(src_parquet)
                df["episode_index"] = ep_off  + df["episode_index"].astype("int64")
                df["index"]         = step_off + df["index"].astype("int64")
                if "task_index" in df.columns:
                    df["task_index"] = df["task_index"].astype("int64").map(task_remap)
                tgt_ep    = ep_off + local_ep
                tgt_chunk = tgt_ep // CHUNK_SIZE
                tgt_dir   = os.path.join(target_dir, "data", f"chunk-{tgt_chunk:03d}")
                os.makedirs(tgt_dir, exist_ok=True)
                df.to_parquet(os.path.join(tgt_dir, f"episode_{tgt_ep:06d}.parquet"), index=False)

            for vk in video_keys:
                src_mp4 = os.path.join(d, "videos", f"chunk-{src_chunk:03d}",
                                       vk, f"episode_{local_ep:06d}.mp4")
                if os.path.exists(src_mp4):
                    tgt_ep    = ep_off + local_ep
                    tgt_chunk = tgt_ep // CHUNK_SIZE
                    tgt_vdir  = os.path.join(target_dir, "videos",
                                             f"chunk-{tgt_chunk:03d}", vk)
                    os.makedirs(tgt_vdir, exist_ok=True)
                    shutil.copy2(src_mp4, os.path.join(tgt_vdir, f"episode_{tgt_ep:06d}.mp4"))


# ──────────────────────────────────────────────────────────────────────────────
# Two-phase multi-node helpers
# ──────────────────────────────────────────────────────────────────────────────
def _collect_robot_chunk_dirs(dataset_dir: Path, robot: str) -> List[str]:
    prefix = f"_tmp_{robot}_"
    dirs = []
    for d in dataset_dir.iterdir():
        if d.is_dir() and d.name.startswith(prefix):
            suffix = d.name[len(prefix):]
            if len(suffix) == 4 and suffix.isdigit():
                dirs.append(str(d))
    return sorted(dirs)


def _setup_log_tee(output_root: Path, dataset_name: str, rank: int, world_size: int) -> None:
    if world_size <= 1:
        return
    try:
        from datetime import datetime as _dt
        _ts = _dt.now().strftime("%Y%m%d_%H%M%S")
        _log_dir = output_root / dataset_name / "convert_logs"
        _log_dir.mkdir(parents=True, exist_ok=True)
        _log_path = _log_dir / f"rank_{rank:02d}_of_{world_size:02d}_{_ts}.log"

        class _Tee:
            def __init__(self, *streams):
                self.streams = streams
            def write(self, s):
                for st in self.streams:
                    try: st.write(s); st.flush()
                    except Exception: pass
            def flush(self):
                for st in self.streams:
                    try: st.flush()
                    except Exception: pass

        _fh = open(_log_path, "a", buffering=1)
        sys.stdout = _Tee(sys.__stdout__, _fh)
        sys.stderr = _Tee(sys.__stderr__, _fh)
        print(f"[log] tee → {_log_path}", flush=True)
    except Exception as _e:
        print(f"[log] tee setup failed: {_e}", flush=True)


def _run_chunks_stage(
    data_root: Path,
    output_root: Path,
    dataset_name: str,
    setup: str,
    robots: List[str],
    workers: int,
    invalid_threshold: float,
    dry_run: bool,
    rank: int,
    world_size: int,
) -> None:
    ep_dirs_all = sorted(
        [str(data_root / e.name) for e in os.scandir(data_root)
         if e.is_dir() and e.name.isdigit()],
        key=lambda p: int(Path(p).name)
    )
    if not ep_dirs_all:
        print("[chunks] No episode dirs found.")
        return

    dataset_fps = _probe_dataset_fps(ep_dirs_all, n=10)
    n_chunks = max(1, workers, math.ceil(world_size * workers / max(1, len(robots))))
    chunk_sz  = math.ceil(len(ep_dirs_all) / n_chunks)
    chunks    = [ep_dirs_all[i * chunk_sz:(i + 1) * chunk_sz] for i in range(n_chunks)]
    chunks    = [c for c in chunks if c]

    all_pairs: List[tuple] = []
    for robot in robots:
        for chunk_idx, chunk_eps in enumerate(chunks):
            all_pairs.append((robot, chunk_idx, chunk_eps, dataset_fps))

    my_pairs = all_pairs[rank::world_size]
    print(f"[chunks] rank={rank}/{world_size}: {len(my_pairs)}/{len(all_pairs)} pairs")
    if not my_pairs:
        return

    args_list = [
        (chunk_idx, chunk_eps, robot, setup, str(output_root), dataset_name,
         invalid_threshold, dry_run, CHUNK_SIZE, dataset_fps, True)
        for robot, chunk_idx, chunk_eps, dataset_fps in my_pairs
    ]

    n_proc = min(len(args_list), workers)
    if n_proc > 1:
        with Pool(processes=n_proc) as pool:
            pool.starmap(_worker_chunk, args_list)
    else:
        for a in tqdm(args_list, desc=f"rank{rank}"):
            _worker_chunk(*a)

    print(f"[chunks] rank={rank}/{world_size}: done.")


def _merge_one_robot(args: tuple) -> dict | None:
    robot, dataset_dir, data_root, setup, keep_chunks = args
    dataset_dir = Path(dataset_dir)
    robot_out   = dataset_dir / robot
    log_p = robot_out / "meta" / "conversion_log.json"

    if log_p.exists():
        try:
            prev = json.loads(log_p.read_text())
            if prev.get("accounting_ok") and not prev.get("n_errors", 0):
                print(f"[merge] {robot}: already merged, skipping. "
                      f"Delete {robot_out} to re-merge.", flush=True)
                return {"robot": robot,
                        "episodes":      prev.get("n_written",       0),
                        "skipped":       prev.get("n_skipped",       0),
                        "total_frames":  prev.get("total_frames",    0),
                        "invalid_frames":prev.get("invalid_frames",  0)}
        except Exception:
            pass

    chunk_dirs = _collect_robot_chunk_dirs(dataset_dir, robot)
    if not chunk_dirs:
        print(f"[merge] {robot}: no chunk dirs found.", flush=True)
        return None

    print(f"[merge] {robot}: merging {len(chunk_dirs)} chunks → {robot_out}", flush=True)
    chunk_results = [{"chunk_out": d} for d in chunk_dirs]
    for d in chunk_dirs:
        stats_path = Path(d) / "meta" / "_chunk_stats.json"
        if stats_path.exists() and json.loads(stats_path.read_text()).get("error_count", 0):
            raise RuntimeError(f"Cannot merge failed conversion chunk: {d}")
    if robot_out.exists():
        raise FileExistsError(f"Output already exists: {robot_out}; choose a new output directory")
    _merge_chunks(chunk_results, str(robot_out), global_meta=None)

    meta_dir = robot_out / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    valid_chunk_dirs = [
        d for d in chunk_dirs
        if all(os.path.exists(os.path.join(d, "meta", fn))
               for fn in ("info.json", "tasks.jsonl", "episodes.jsonl"))
    ]
    all_exclusions: List[tuple] = []
    ep_off = 0
    for d in valid_chunk_dirs:
        excl_p = os.path.join(d, "meta", "_exclude_frames.pkl")
        if os.path.exists(excl_p):
            for local_ep, fidx in pickle.load(open(excl_p, "rb")):
                all_exclusions.append((local_ep + ep_off, fidx))
        eps_p = os.path.join(d, "meta", "episodes.jsonl")
        ep_off += sum(1 for _ in open(eps_p)) if os.path.exists(eps_p) else 0
    with open(meta_dir / "exclude_steps.pkl", "wb") as f:
        pickle.dump(all_exclusions, f)

    total_frames = invalid_frames = error_count = 0
    skip_by_reason: dict = {}
    for d in chunk_dirs:
        sp = os.path.join(d, "meta", "_chunk_stats.json")
        if os.path.exists(sp):
            cs = json.load(open(sp))
            total_frames   += cs.get("total_frames",   0)
            invalid_frames += cs.get("invalid_frames", 0)
            error_count    += cs.get("error_count",    0)
            for r, c in cs.get("skip_by_reason", {}).items():
                skip_by_reason[r] = skip_by_reason.get(r, 0) + c

    eps_p = robot_out / "meta" / "episodes.jsonl"
    n_written = sum(1 for _ in open(eps_p)) if eps_p.exists() else 0
    n_input   = sum(1 for e in os.scandir(Path(data_root))
                    if e.is_dir() and e.name.isdigit())
    n_skipped = sum(skip_by_reason.values())
    accounting_ok = (n_written + n_skipped + error_count == n_input)

    log = {
        "robot":            robot,
        "data_root":        Path(data_root).name,
        "setup":            setup,
        "n_input_episodes": n_input,
        "n_written":        n_written,
        "n_skipped":        n_skipped,
        "n_errors":         error_count,
        "skip_by_reason":   skip_by_reason,
        "total_frames":     total_frames,
        "invalid_frames":   invalid_frames,
        "invalid_pct":      round(100 * invalid_frames / max(total_frames, 1), 2),
        "accounting_ok":    accounting_ok,
        "timestamp":        time.strftime("%Y-%m-%dT%H:%M:%S"),
        "stage":            "merge",
        "chunks_merged":    len(chunk_dirs),
    }
    with open(meta_dir / "conversion_log.json", "w") as f:
        json.dump(log, f, indent=2)

    status = "OK" if accounting_ok else "WARN accounting mismatch"
    print(f"[merge] {robot}: {status} — {n_written} eps, "
          f"{total_frames} frames, accounting_ok={accounting_ok}", flush=True)

    if not keep_chunks:
        for d in chunk_dirs:
            shutil.rmtree(d, ignore_errors=True)

    return {"robot": robot, "episodes": n_written, "skipped": n_skipped,
            "total_frames": total_frames, "invalid_frames": invalid_frames}


def _run_merge_stage(
    data_root: Path,
    output_root: Path,
    dataset_name: str,
    setup: str,
    robots: List[str],
    keep_chunks: bool,
    workers: int = 1,
) -> List[dict]:
    dataset_dir = output_root / dataset_name

    if not robots:
        found: set = set()
        if dataset_dir.exists():
            for d in dataset_dir.iterdir():
                if d.is_dir() and d.name.startswith("_tmp_"):
                    suffix = d.name[5:]
                    parts  = suffix.rsplit("_", 1)
                    if len(parts) == 2 and len(parts[1]) == 4 and parts[1].isdigit():
                        if parts[0] in ALL_ROBOTS:
                            found.add(parts[0])
        robots = sorted(found)
        if not robots:
            print("[merge] No _tmp_* chunk dirs found.")
            return []
        print(f"[merge] Auto-detected robots: {robots}")

    args_list = [(robot, str(dataset_dir), str(data_root), setup, keep_chunks) for robot in robots]
    n_workers = min(workers, len(robots))

    if n_workers > 1:
        with Pool(processes=n_workers) as pool:
            results = pool.map(_merge_one_robot, args_list)
    else:
        results = [_merge_one_robot(a) for a in args_list]

    return [r for r in results if r is not None]


# ──────────────────────────────────────────────────────────────────────────────
# Single-machine convert for one robot
# ──────────────────────────────────────────────────────────────────────────────
def convert_robot(
    data_root: Path,
    output_root: Path,
    dataset_name: str,
    robot: str,
    setup: str,
    workers: int,
    invalid_threshold: float,
    dry_run: bool,
    keep_chunks: bool,
) -> dict:
    t0 = time.time()

    ep_dirs = sorted(
        [str(data_root / e.name) for e in os.scandir(data_root)
         if e.is_dir() and e.name.isdigit()],
        key=lambda p: int(Path(p).name)
    )
    if not ep_dirs:
        raise FileNotFoundError(f"No episode dirs in {data_root}")

    print(f"[convert] {robot}: {len(ep_dirs)} demos in {data_root}")

    robot_out_dir = output_root / dataset_name / robot
    log_path = robot_out_dir / "meta" / "conversion_log.json"
    if log_path.exists() and not dry_run:
        try:
            prev = json.loads(log_path.read_text())
            if prev.get("accounting_ok") and not prev.get("n_errors", 0):
                print(f"[convert] {robot}: already converted, skipping. "
                      f"Delete {robot_out_dir} to re-convert.")
                return {"robot": robot,
                        "episodes":       prev.get("n_written",    0),
                        "skipped":        prev.get("n_skipped",    0),
                        "total_frames":   prev.get("total_frames", 0),
                        "invalid_frames": prev.get("invalid_frames", 0),
                        "output_path":    str(robot_out_dir),
                        "elapsed_sec":    0}
        except Exception:
            pass

    dataset_fps = _probe_dataset_fps(ep_dirs, n=10)

    n_chunks  = max(1, workers)
    chunk_sz  = math.ceil(len(ep_dirs) / n_chunks)
    chunks    = [ep_dirs[i * chunk_sz:(i + 1) * chunk_sz] for i in range(n_chunks)]
    chunks    = [c for c in chunks if c]

    args_list = [
        (i, chunks[i], robot, setup, str(output_root), dataset_name,
         invalid_threshold, dry_run, CHUNK_SIZE, dataset_fps)
        for i in range(len(chunks))
    ]

    if workers > 1:
        with Pool(processes=len(chunks)) as pool:
            results = pool.starmap(_worker_chunk, args_list)
    else:
        results = [_worker_chunk(*a) for a in args_list]

    global_meta: List[dict] = []
    all_exclusions: List[tuple] = []
    total_frames = invalid_frames_n = error_count = 0
    skip_by_reason: dict = {}
    global_offset = 0

    for r in results:
        for local_ep, fidx in r["exclusion_frames"]:
            all_exclusions.append((local_ep + global_offset, fidx))
        global_meta.extend(r["meta_list"])
        total_frames     += r["total_frames"]
        invalid_frames_n += r["invalid_frames"]
        for reason, cnt in r.get("skip_by_reason", {}).items():
            skip_by_reason[reason] = skip_by_reason.get(reason, 0) + cnt
        error_count  += r["error_count"]
        global_offset += len(r["meta_list"])

    n_episodes = len(global_meta)
    skip_count = sum(skip_by_reason.values())

    total_accounted = n_episodes + skip_count + error_count
    if total_accounted != len(ep_dirs):
        print(f"[convert] WARN accounting mismatch for {robot}: "
              f"input={len(ep_dirs)}, written={n_episodes}, "
              f"skipped={skip_count}, errors={error_count}")

    print(f"[convert] {robot}: {n_episodes} written, {skip_count} skipped, {error_count} errors"
          f"  frames={total_frames}, invalid={invalid_frames_n} "
          f"({100*invalid_frames_n/max(total_frames,1):.1f}%)")
    if skip_by_reason:
        print("          skip breakdown: " +
              ", ".join(f"{r}={c}" for r, c in sorted(skip_by_reason.items())))

    if dry_run or n_episodes == 0:
        return {"robot": robot, "episodes": n_episodes,
                "skipped": skip_count, "total_frames": total_frames}

    robot_out = output_root / dataset_name / robot
    if robot_out.exists():
        raise FileExistsError(f"Output already exists: {robot_out}; choose a new output directory")
    _merge_chunks(results, str(robot_out), global_meta)

    meta_dir = robot_out / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    with open(meta_dir / "exclude_steps.pkl", "wb") as f:
        pickle.dump(all_exclusions, f)

    elapsed = time.time() - t0
    log = {
        "robot":            robot,
        "data_root":        Path(data_root).name,
        "setup":            setup,
        "dataset_fps":      dataset_fps,
        "n_input_episodes": len(ep_dirs),
        "n_written":        n_episodes,
        "n_skipped":        skip_count,
        "n_errors":         error_count,
        "skip_by_reason":   skip_by_reason,
        "total_frames":     total_frames,
        "invalid_frames":   invalid_frames_n,
        "invalid_pct":      round(100 * invalid_frames_n / max(total_frames, 1), 2),
        "accounting_ok":    (n_episodes + skip_count + error_count == len(ep_dirs)),
        "timestamp":        time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec":      round(elapsed, 1),
    }
    if not keep_chunks:
        for r in results:
            if r["chunk_out"] and os.path.exists(r["chunk_out"]):
                shutil.rmtree(r["chunk_out"], ignore_errors=True)
    with open(meta_dir / "conversion_log.json", "w") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)

    print(f"[convert] {robot}: done in {elapsed:.0f}s → {robot_out}")
    return {
        "robot":          robot,
        "episodes":       n_episodes,
        "skipped":        skip_count,
        "total_frames":   total_frames,
        "invalid_frames": invalid_frames_n,
        "output_path":    str(robot_out),
        "elapsed_sec":    elapsed,
    }


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Convert ego2robot pipeline output to LeRobot v2 format."
    )
    ap.add_argument("--data_root",    required=True,
                    help="Egoverse dataset root (contains 0/, 1/, 2/, …)")
    ap.add_argument("--output",       required=True,
                    help="Output root directory")
    ap.add_argument("--dataset_name", required=True,
                    help="Dataset name used as output subdirectory")
    ap.add_argument("--robot",        default=None,
                    help="Single robot to convert (default: all found)")
    ap.add_argument("--setup",        default="shoulders",
                    help="Bimanual setup name (default: shoulders)")
    ap.add_argument("--workers",      type=int, default=16,
                    help="Parallel workers (default 16)")
    ap.add_argument("--invalid_threshold", type=float, default=0.6,
                    help="Skip episodes with >= this fraction of invalid frames (default 0.6)")
    ap.add_argument("--dry_run",      action="store_true",
                    help="Count episodes without writing files")
    ap.add_argument("--keep_chunks",  action="store_true",
                    help="Keep temporary chunk directories after merge")
    ap.add_argument("--stage",
                    choices=["all", "chunks", "merge"],
                    default="all",
                    help=("'all': single-pass, robot-level sharding. "
                          "'chunks': process only (no merge) — finer-grained multi-node. "
                          "'merge': merge existing _tmp_* dirs (run on one node after chunks)."))
    args = ap.parse_args()

    data_root   = Path(args.data_root)
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    if not data_root.is_dir():
        print(f"ERROR: data_root not found: {data_root}")
        sys.exit(1)

    # Determine robots
    if args.robot:
        robots = [args.robot]
    elif args.stage == "merge":
        robots = []  # auto-detected inside _run_merge_stage
    else:
        robots = list(ALL_ROBOTS)
        print(f"[convert] Using all {len(robots)} robots: {robots}")

    # Stage routing
    if args.stage == "chunks":
        rank, world_size = _detect_rank_worldsize()
        _setup_log_tee(output_root, args.dataset_name, rank, world_size)
        _run_chunks_stage(
            data_root, output_root, args.dataset_name, args.setup, robots,
            args.workers, args.invalid_threshold, args.dry_run, rank, world_size,
        )
        return

    if args.stage == "merge":
        all_stats = _run_merge_stage(
            data_root, output_root, args.dataset_name, args.setup,
            robots, args.keep_chunks, workers=args.workers,
        )
        if all_stats:
            print("\n" + "─" * 72)
            print(f"{'Robot':<16} {'Episodes':>9} {'Skipped':>8} {'Frames':>10} {'Invalid%':>9}")
            print("─" * 72)
            for s in all_stats:
                pct = 100 * s.get("invalid_frames", 0) / max(s.get("total_frames", 1), 1)
                print(f"{s['robot']:<16} {s['episodes']:>9} {s['skipped']:>8} "
                      f"{s.get('total_frames', 0):>10} {pct:>8.1f}%")
            print("─" * 72)
            stats_out = output_root / args.dataset_name / "conversion_stats.json"
            stats_out.parent.mkdir(parents=True, exist_ok=True)
            with open(stats_out, "w") as f:
                json.dump(all_stats, f, indent=2)
            print(f"\n[merge] Stats → {stats_out}")
        return

    # stage == "all": single-pass, shard by robot across nodes
    rank, world_size = _detect_rank_worldsize()
    if world_size > 1:
        robots = robots[rank::world_size]
        print(f"[convert] rank={rank}/{world_size}: robots={robots}")
        if not robots:
            print(f"[convert] rank={rank}/{world_size}: nothing to do.")
            sys.exit(0)
        _setup_log_tee(output_root, args.dataset_name, rank, world_size)

    all_stats = []
    for robot in robots:
        stats = convert_robot(
            data_root=data_root,
            output_root=output_root,
            dataset_name=args.dataset_name,
            robot=robot,
            setup=args.setup,
            workers=args.workers,
            invalid_threshold=args.invalid_threshold,
            dry_run=args.dry_run,
            keep_chunks=args.keep_chunks,
        )
        all_stats.append(stats)

    print("\n" + "─" * 72)
    print(f"{'Robot':<16} {'Episodes':>9} {'Skipped':>8} {'Frames':>10} {'Invalid%':>9}")
    print("─" * 72)
    for s in all_stats:
        pct = 100 * s.get("invalid_frames", 0) / max(s.get("total_frames", 1), 1)
        print(f"{s['robot']:<16} {s['episodes']:>9} {s['skipped']:>8} "
              f"{s.get('total_frames', 0):>10} {pct:>8.1f}%")
    print("─" * 72)

    if not args.dry_run:
        fn = f"conversion_stats_rank{rank:02d}.json" if world_size > 1 else "conversion_stats.json"
        stats_out = output_root / args.dataset_name / fn
        stats_out.parent.mkdir(parents=True, exist_ok=True)
        with open(stats_out, "w") as f:
            json.dump(all_stats, f, indent=2)
        print(f"\n[convert] Stats → {stats_out}")


if __name__ == "__main__":
    main()
