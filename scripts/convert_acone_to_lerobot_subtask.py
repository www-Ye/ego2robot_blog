#!/usr/bin/env python3
"""Convert ACone ego2robot training data to LeRobot v2 format with subtask splitting.

Reads training_data_{robot}_{setup}.npz + subtask_processor/subtasks.json,
trims invalid head/tail frames, splits by subtask into separate episodes.

Input:  processed demo dirs with training_data + optional subtasks.json
Output: LeRobot v2 dataset

Usage:
  python scripts/convert_acone_to_lerobot_subtask.py \\
      --data_root /path/to/arx_processed \\
      --output /path/to/arx_lerobot \\
      --task_name "bimanual manipulation task"
"""
import argparse
import json
import os
import pickle
import shutil
import numpy as np
import mujoco
import cv2
from scipy.spatial.transform import Rotation
from pathlib import Path
from tqdm import tqdm
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from ego2robot.utils.frame_utils import source_frame_indices

# EEF rotation alignment: R_aligned = R_original @ Rx(-90)
# Matches arx_data/eef_align.py — unifies to x=forward, y=palm, z=left
_T_ALIGN = Rotation.from_euler("YXZ", [0, -90, 0], degrees=True).as_matrix()

def _align_eef_rotation(eef_14d):
    out = eef_14d.copy()
    for s in [slice(3, 6), slice(10, 13)]:
        R = Rotation.from_euler("xyz", out[s])
        out[s] = (R * Rotation.from_matrix(_T_ALIGN)).as_euler("xyz").astype(np.float32)
    return out

ROBOT = "ACone"
SETUP = "shoulders"
LEFT_ARMBASE_OFFSET = np.array([0.08016067, 0.24943751, 0.11559218])
RIGHT_ARMBASE_OFFSET = np.array([0.08016067, -0.24943751, 0.11559218])
ACONE_SCENE_XML = os.environ.get(
    "ACONE_SCENE_XML",
    str(Path(__file__).resolve().parent.parent / "ego2robot/robot/xml/acone/scene.xml"),
)

_fk_model = None
_fk_data = None


def _ensure_fk_model():
    global _fk_model, _fk_data
    if _fk_model is not None:
        return
    _fk_model = mujoco.MjModel.from_xml_path(ACONE_SCENE_XML)
    _fk_data = mujoco.MjData(_fk_model)


def load_training_data(demo_path):
    td_path = os.path.join(demo_path, f"training_data_{ROBOT}_{SETUP}.npz")
    if not os.path.exists(td_path):
        return None
    return dict(np.load(td_path, allow_pickle=True))


def load_subtasks(demo_path):
    st_path = os.path.join(demo_path, "subtask_processor", "subtasks.json")
    if not os.path.exists(st_path):
        return None
    with open(st_path) as f:
        data = json.load(f)
    return data.get("subtasks", None)


def build_state(td, t):
    jl = td['actual_joints_left'][t]
    jr = td['actual_joints_right'][t]
    gl = td['actual_gripper_align_qpos_left'][t]
    gr = td['actual_gripper_align_qpos_right'][t]
    return np.concatenate([jl, [gl], jr, [gr]]).astype(np.float32)


def build_eef(td, t):
    _ensure_fk_model()
    m, d = _fk_model, _fk_data
    jl = td['actual_joints_left'][t]
    jr = td['actual_joints_right'][t]

    d.qpos[:] = 0
    for i, jn in enumerate(["left_joint1", "left_joint2", "left_joint3",
                             "left_joint4", "left_joint5", "left_joint6"]):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            d.qpos[m.jnt_qposadr[jid]] = jl[i]
    for i, jn in enumerate(["right_joint11", "right_joint12", "right_joint13",
                             "right_joint14", "right_joint15", "right_joint16"]):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            d.qpos[m.jnt_qposadr[jid]] = jr[i]
    mujoco.mj_forward(m, d)

    L6 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_link6")
    R16 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_link16")

    pl = d.xpos[L6] - LEFT_ARMBASE_OFFSET
    pr = d.xpos[R16] - RIGHT_ARMBASE_OFFSET
    el = Rotation.from_matrix(d.xmat[L6].reshape(3, 3)).as_euler('xyz').astype(np.float32)
    er = Rotation.from_matrix(d.xmat[R16].reshape(3, 3)).as_euler('xyz').astype(np.float32)
    gl = td['actual_gripper_align_qpos_left'][t]
    gr = td['actual_gripper_align_qpos_right'][t]
    eef = np.concatenate([pl, el, [gl], pr, er, [gr]]).astype(np.float32)
    return _align_eef_rotation(eef)


def build_features():
    return {
        "observation.images.head": {
            "dtype": "video",
            "shape": (480, 640, 3),
            "names": ["height", "width", "rgb"],
        },
        "observation.state": {"dtype": "float32", "shape": (14,)},
        "observation.eef": {"dtype": "float32", "shape": (14,)},
        "action": {"dtype": "float32", "shape": (14,)},
        "action_eef": {"dtype": "float32", "shape": (14,)},
    }


def apply_eef_jump_filter(td, pos_threshold=0.03, rot_threshold=0.3):
    """Mark per-hand valid as False if EEF jumps too much between consecutive frames.

    Modifies td['valid_left'], td['valid_right'], then recomputes td['valid'].

    Returns:
        n_filtered: count of newly invalidated frames
    """
    from scipy.spatial.transform import Rotation

    valid_l = td['valid_left'].copy()
    valid_r = td['valid_right'].copy()
    T = len(valid_l)
    n_filtered = 0

    for side, valid_side in [('left', valid_l), ('right', valid_r)]:
        eef_pos = td.get(f'actual_pos_{side}')
        eef_rot = td.get(f'actual_orixyzw_{side}')
        if eef_pos is None or len(eef_pos) < 2:
            continue
        for t in range(1, T):
            if not valid_side[t] or not valid_side[t-1]:
                continue
            dp = np.linalg.norm(eef_pos[t] - eef_pos[t-1])
            if dp > pos_threshold:
                valid_side[t] = False
                n_filtered += 1
                continue
            if eef_rot is not None:
                try:
                    R_prev = Rotation.from_quat(eef_rot[t-1])
                    R_curr = Rotation.from_quat(eef_rot[t])
                    dr = (R_prev.inv() * R_curr).magnitude()
                    if dr > rot_threshold:
                        valid_side[t] = False
                        n_filtered += 1
                except Exception:
                    pass

    td['valid_left'] = valid_l
    td['valid_right'] = valid_r

    # Stabilize: merge short valid runs (<min_run frames) into invalid
    min_run = 5
    for valid_side in [td['valid_left'], td['valid_right']]:
        i = 0
        while i < T:
            if valid_side[i]:
                j = i
                while j < T and valid_side[j]:
                    j += 1
                if j - i < min_run:
                    valid_side[i:j] = False
                    n_filtered += (j - i)
                i = j
            else:
                i += 1

    hand_det_l = td.get('hand_detected_left', np.ones(T, dtype=bool))
    hand_det_r = td.get('hand_detected_right', np.ones(T, dtype=bool))
    both_nd = td.get('both_hands_nd', np.zeros(T, dtype=bool))
    td['valid'] = (hand_det_l & td['valid_left']) | (hand_det_r & td['valid_right']) | (both_nd & td['valid_left'] & td['valid_right'])
    return n_filtered


def convert(args):
    data_root = Path(args.data_root)
    output = Path(args.output)
    min_valid_rate = args.min_valid_rate
    min_episode_len = args.min_episode_len
    worker_id = args.worker_id
    num_workers = args.num_workers

    if num_workers > 1:
        chunk_output = output / f"_chunk_{worker_id:04d}"
    else:
        chunk_output = output

    if chunk_output.exists():
        shutil.rmtree(str(chunk_output))

    demos = sorted([d for d in data_root.iterdir()
                    if d.is_dir() and d.name.isdigit()],
                   key=lambda x: int(x.name))

    valid_demos = []
    for d in demos:
        td = load_training_data(str(d))
        if td is not None and 'actual_gripper_align_qpos_left' in td:
            valid_demos.append(d)
    print(f"Found {len(valid_demos)}/{len(demos)} demos with training data")

    if num_workers > 1:
        valid_demos = valid_demos[worker_id::num_workers]
        print(f"[Worker {worker_id}/{num_workers}] processing {len(valid_demos)} demos")

    dataset = LeRobotDataset.create(
        repo_id=chunk_output.name,
        fps=30,
        root=str(chunk_output),
        features=build_features(),
    )

    exclusion_frames = []
    ep_idx = 0
    total_frames = 0
    skipped_demos = 0
    skipped_subtasks = 0

    for demo_path in tqdm(valid_demos, desc="Converting"):
        td = load_training_data(str(demo_path))
        n_jump = apply_eef_jump_filter(td, pos_threshold=args.jump_threshold, rot_threshold=args.rot_threshold)
        if n_jump > 0:
            print(f"  {demo_path.name}: filtered {n_jump} EEF jump frames")
        valid = td['valid']
        T = len(valid)
        frame_indices = source_frame_indices(td, demo_path, SETUP)

        # Adaptive trim using is_blend flag and active_valid
        TRIM_PAD = 5
        valid_indices = np.where(valid)[0]
        both_nd = td.get('both_hands_nd', None)
        blend_flag = td.get('is_blend', None)
        if both_nd is None or blend_flag is None:
            raise KeyError(f"training_data missing required flags: both_hands_nd={both_nd is not None}, is_blend={blend_flag is not None}. Re-run robot_inpaint.")
        if len(valid_indices) == 0:
            print(f"  {demo_path.name}: no valid frames after jump filter, skipping")
            skipped_demos += 1
            continue

        active_valid = ~both_nd & valid
        av_indices = np.where(active_valid)[0]
        if len(av_indices) > 0:
            first_av = int(av_indices[0])
            last_av = int(av_indices[-1])

            # Find blend start: first is_blend frame before first_av
            blend_head = np.where(blend_flag[:first_av])[0]
            blend_start = int(blend_head[0]) if len(blend_head) > 0 else first_av

            # Find blend end: last is_blend frame after last_av
            blend_tail = np.where(blend_flag[last_av:])[0]
            blend_end = int(last_av + blend_tail[-1]) if len(blend_tail) > 0 else last_av

            demo_start = max(0, blend_start - TRIM_PAD)
            demo_end = min(T - 1, blend_end + TRIM_PAD)
        else:
            demo_start = 0
            demo_end = T - 1

        subtasks = load_subtasks(str(demo_path))
        if subtasks is None:
            raise FileNotFoundError(f"subtask_processor/subtasks.json not found in {demo_path}. Run subtask stage first.")

        episodes = []
        for st in subtasks:
            if st.get('vlm_verified') == False:
                skipped_subtasks += len(st.get('descriptions') or [st['description']])
                continue
            sf = st.get("start_frame", 0)
            ef = st.get("end_frame", T - 1)
            step_mask = (frame_indices >= sf) & (frame_indices <= ef)
            step_indices = np.where(step_mask)[0]
            if len(step_indices) == 0:
                continue
            s0 = max(int(step_indices[0]), demo_start)
            s1 = min(int(step_indices[-1]), demo_end)
            if s1 <= s0:
                continue
            descs = st.get("descriptions") or [st["description"]]
            for desc in descs:
                episodes.append({
                    "description": desc,
                    "start_step": s0,
                    "end_step": s1,
                })

        video_path = demo_path / f"video_overlay_{ROBOT}_{SETUP}.mp4"
        if not video_path.exists():
            skipped_demos += 1
            continue

        cap = cv2.VideoCapture(str(video_path))

        for ep_info in episodes:
            s0 = ep_info["start_step"]
            s1 = ep_info["end_step"]
            task_name = ep_info["description"]

            ep_len = s1 - s0 + 1
            if ep_len < min_episode_len:
                skipped_subtasks += 1
                continue

            valid_count = int(valid[s0:s1+1].sum())
            valid_rate = valid_count / ep_len
            if valid_rate < min_valid_rate:
                print(f"  {demo_path.name} subtask '{task_name[:40]}': valid={valid_rate:.0%} < {min_valid_rate:.0%}, skipping")
                skipped_subtasks += 1
                continue

            for fidx in range(ep_len):
                if not valid[s0 + fidx]:
                    exclusion_frames.append((ep_idx, fidx))

            cap.set(cv2.CAP_PROP_POS_FRAMES, s0)

            for t in range(s0, s1 + 1):
                state = build_state(td, t)
                eef = build_eef(td, t)

                if t < T - 1:
                    next_state = build_state(td, t + 1)
                    next_eef = build_eef(td, t + 1)
                else:
                    next_state = state.copy()
                    next_eef = eef.copy()

                ret, frame_bgr = cap.read()
                if not ret:
                    frame_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
                else:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

                frame_dict = {
                    "observation.images.head": Image.fromarray(frame_rgb),
                    "observation.state": state,
                    "observation.eef": eef,
                    "action": next_state,
                    "action_eef": next_eef,
                }
                dataset.add_frame(frame_dict, task=task_name)

            dataset.save_episode()
            ep_idx += 1
            total_frames += ep_len

        cap.release()

    meta_dir = chunk_output / "meta"
    modality = {
        "state": {
            "left_joint": {"original_key": "observation.state", "start": 0, "end": 6, "type": "abs_joint"},
            "left_gripper": {"original_key": "observation.eef", "start": 6, "end": 7, "type": "abs_joint"},
            "left_eef.pos": {"original_key": "observation.eef", "start": 0, "end": 3, "type": "abs_euler"},
            "left_eef.rot": {"original_key": "observation.eef", "start": 3, "end": 6, "type": "abs_euler"},
            "right_joint": {"original_key": "observation.state", "start": 7, "end": 13, "type": "abs_joint"},
            "right_gripper": {"original_key": "observation.eef", "start": 13, "end": 14, "type": "abs_joint"},
            "right_eef.pos": {"original_key": "observation.eef", "start": 7, "end": 10, "type": "abs_euler"},
            "right_eef.rot": {"original_key": "observation.eef", "start": 10, "end": 13, "type": "abs_euler"},
        },
        "action": {
            "left_joint": {"original_key": "observation.state", "start": 0, "end": 6, "type": "abs_joint"},
            "left_gripper": {"original_key": "observation.eef", "start": 6, "end": 7, "type": "abs_joint"},
            "left_eef.pos": {"original_key": "observation.eef", "start": 0, "end": 3, "type": "abs_euler"},
            "left_eef.rot": {"original_key": "observation.eef", "start": 3, "end": 6, "type": "abs_euler"},
            "right_joint": {"original_key": "observation.state", "start": 7, "end": 13, "type": "abs_joint"},
            "right_gripper": {"original_key": "observation.eef", "start": 13, "end": 14, "type": "abs_joint"},
            "right_eef.pos": {"original_key": "observation.eef", "start": 7, "end": 10, "type": "abs_euler"},
            "right_eef.rot": {"original_key": "observation.eef", "start": 10, "end": 13, "type": "abs_euler"},
        },
        "video": {"main": {"original_key": "observation.images.head"}},
        "annotation": {"task_description": {"original_key": "task_index"}},
    }
    with open(meta_dir / "modality.json", "w") as f:
        json.dump(modality, f, indent=4)

    if exclusion_frames:
        with open(meta_dir / "exclude_steps.pkl", "wb") as f:
            pickle.dump(exclusion_frames, f)

    print(f"\nDone: {ep_idx} episodes ({skipped_demos} demos skipped, "
          f"{skipped_subtasks} subtasks skipped), "
          f"{total_frames} frames ({len(exclusion_frames)} excluded steps) -> {chunk_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True,
                        help="Root dir containing numbered demo folders (e.g. 0/, 1/, ...)")
    parser.add_argument("--output", required=True,
                        help="Output LeRobot dataset directory")
    parser.add_argument("--task_name", default="manipulation",
                        help="Default task description (overridden by subtask descriptions)")
    parser.add_argument("--min_valid_rate", type=float, default=0.4,
                        help="Min valid frame ratio to include an episode")
    parser.add_argument("--min_episode_len", type=int, default=10,
                        help="Min episode length in frames")
    parser.add_argument("--jump_threshold", type=float, default=0.03,
                        help="EEF position jump threshold in meters (default 3cm)")
    parser.add_argument("--rot_threshold", type=float, default=0.3,
                        help="EEF rotation jump threshold in radians (default 0.3≈17°)")
    parser.add_argument("--worker-id", type=int, default=0,
                        help="Worker ID for parallel processing (0-indexed)")
    parser.add_argument("--num-workers", type=int, default=1,
                        help="Total number of parallel workers")
    args = parser.parse_args()
    convert(args)
