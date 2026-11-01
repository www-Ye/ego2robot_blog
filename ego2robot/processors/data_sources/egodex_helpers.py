"""
EgoDex data utilities.

Loads EgoDex lerobot format (parquet + mp4) and converts to the pipeline
data structures. Handles the 25-joint → 21-joint (MANO) mapping, camera
intrinsics/extrinsics, and EEF frame construction.
"""

import json
import numpy as np
import os
import cv2
import av
import pyarrow.parquet as pq


# ── EgoDex 25-joint → MANO 21-joint mapping ─────────────────────────
#
# EgoDex 25 joints:
#   0: Wrist
#   1-5:   Index   (Metacarpal, Knuckle/MCP, IntermediateBase/PIP, IntermediateTip/DIP, Tip)
#   6-10:  Middle  (Metacarpal, Knuckle/MCP, IntermediateBase/PIP, IntermediateTip/DIP, Tip)
#   11-15: Ring    (Metacarpal, Knuckle/MCP, IntermediateBase/PIP, IntermediateTip/DIP, Tip)
#   16-20: Little  (Metacarpal, Knuckle/MCP, IntermediateBase/PIP, IntermediateTip/DIP, Tip)
#   21-24: Thumb   (Knuckle/CMC, IntermediateBase/MCP, IntermediateTip/IP, Tip)
#
# MANO 21 joints:
#   0: Wrist
#   1-4:   Index  (MCP, PIP, DIP, Tip)
#   5-8:   Middle (MCP, PIP, DIP, Tip)
#   9-12:  Ring   (MCP, PIP, DIP, Tip)
#   13-16: Pinky  (MCP, PIP, DIP, Tip)
#   17-20: Thumb  (CMC, MCP, IP, Tip)
#
# Mapping: drop Metacarpal joints (EgoDex 1, 6, 11, 16)
EGODEX_25_TO_MANO_21 = [0, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24]


def build_eef_frame_from_joints(joints, is_left=False):
    """
    Build EEF coordinate frame from MANO-ordered 21 joints in camera frame.

    Keypoint index convention:
        X-axis: wrist → middle MCP (pointing direction)
        Y-axis: palm normal (toward palm center)
        Z-axis: X × Y (right-hand system)

    Args:
        joints: (T, 21, 3) camera-frame joint positions (MANO order)
        is_left: whether this is the left hand

    Returns:
        R_eef: (T, 3, 3) rotation matrices, columns = [X, Y, Z]
    """
    T = joints.shape[0]
    R_eef = np.zeros((T, 3, 3), dtype=np.float64)

    wrist = joints[:, 0, :]       # (T, 3)
    index_mcp = joints[:, 1, :]   # MANO index 1 = Index MCP
    middle_mcp = joints[:, 5, :]  # MANO index 5 = Middle MCP
    pinky_mcp = joints[:, 13, :]  # MANO index 13 = Pinky MCP

    for t in range(T):
        x_axis = middle_mcp[t] - wrist[t]
        x_norm = np.linalg.norm(x_axis)
        if x_norm < 1e-8:
            R_eef[t] = np.eye(3)
            continue
        x_axis = x_axis / x_norm

        palm_vec = pinky_mcp[t] - index_mcp[t]
        palm_norm = np.linalg.norm(palm_vec)
        if palm_norm < 1e-8:
            R_eef[t] = np.eye(3)
            continue
        palm_vec = palm_vec / palm_norm

        y_raw = np.cross(x_axis, palm_vec)
        y_norm = np.linalg.norm(y_raw)
        if y_norm < 1e-8:
            R_eef[t] = np.eye(3)
            continue
        y_raw = y_raw / y_norm

        if is_left:
            y_axis = -y_raw
        else:
            y_axis = y_raw

        z_axis = np.cross(x_axis, y_axis)
        z_axis = z_axis / (np.linalg.norm(z_axis) + 1e-12)

        R_eef[t, :, 0] = x_axis
        R_eef[t, :, 1] = y_axis
        R_eef[t, :, 2] = z_axis

    return R_eef


class EgoDexEpisode:
    """Load a single EgoDex episode from lerobot format."""

    def __init__(self, data_root, episode_idx, chunk_idx=None):
        """
        Args:
            data_root: path to egodex_v2.1_test/
            episode_idx: integer episode index
            chunk_idx: chunk index (auto-detected if None, assumes 1000 eps/chunk)
        """
        self.data_root = data_root
        self.episode_idx = episode_idx
        if chunk_idx is None:
            chunk_idx = episode_idx // 1000
        self.chunk_idx = chunk_idx

        # Load parquet
        parquet_path = os.path.join(
            data_root, "data", f"chunk-{chunk_idx:03d}",
            f"episode_{episode_idx:06d}.parquet"
        )
        self.df = pq.read_table(parquet_path).to_pandas()
        self.T = len(self.df)

        # Video path
        self.video_path = os.path.join(
            data_root, "videos", f"chunk-{chunk_idx:03d}",
            "observation.image", f"episode_{episode_idx:06d}.mp4"
        )

    def load_video_frames(self):
        """Load all video frames. Returns (T, H, W, 3) BGR array."""
        container = av.open(self.video_path)
        frames = []
        for frame in container.decode(container.streams.video[0]):
            # av returns RGB, convert to BGR for OpenCV
            rgb = frame.to_ndarray(format='rgb24')
            frames.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        container.close()
        return np.stack(frames)

    def get_cam_intrinsics(self, frame_idx=0):
        """Get camera intrinsics matrix (3, 3)."""
        return self.df.iloc[frame_idx]['observation.cam_intrinsics'].reshape(3, 3)

    def get_cam_extrinsics(self):
        """Get per-frame camera extrinsics.

        Parquet only has R_w2c and t_w2c; compute R_c2w and t_c2w from them.

        Returns:
            R_w2c: (T, 3, 3)
            t_w2c: (T, 3)
            R_c2w: (T, 3, 3)
            t_c2w: (T, 3)
        """
        R_w2c = np.stack([self.df.iloc[i]['observation.cam_extrinsics.R_w2c'].reshape(3, 3)
                          for i in range(self.T)])
        t_w2c = np.stack([self.df.iloc[i]['observation.cam_extrinsics.t_w2c'].reshape(3)
                          for i in range(self.T)])
        # c2w = inv(w2c): R_c2w = R_w2c^T, t_c2w = -R_w2c^T @ t_w2c
        R_c2w = R_w2c.transpose(0, 2, 1)
        t_c2w = -np.einsum('tij,tj->ti', R_c2w, t_w2c)
        return R_w2c, t_w2c, R_c2w, t_c2w

    def get_hand_keypoints_cam(self, side='left'):
        """Get 25-joint hand keypoints in camera frame.

        Parquet has world-frame keypoints; transform to camera frame using R_w2c, t_w2c.

        Args:
            side: 'left' or 'right'

        Returns:
            keypoints: (T, 25, 3)
            valid: (T,) bool
        """
        col_kp = f'observation.keypoints_{side}.world'
        col_valid = f'observation.valid_{side}'
        kps_world = np.stack([self.df.iloc[i][col_kp].reshape(25, 3) for i in range(self.T)])
        valid = np.array([self.df.iloc[i][col_valid] for i in range(self.T)], dtype=bool)

        # Transform world → camera: P_cam = R_w2c @ P_world + t_w2c
        R_w2c, t_w2c, _, _ = self.get_cam_extrinsics()
        kps_cam = np.zeros_like(kps_world)
        for i in range(self.T):
            kps_cam[i] = (R_w2c[i] @ kps_world[i].T).T + t_w2c[i]
        return kps_cam, valid

    def get_hand_keypoints_mano21_cam(self, side='left'):
        """Get MANO-21-compatible keypoints in camera frame.

        Returns:
            joints: (T, 21, 3)
            valid: (T,) bool
        """
        kps_25, valid = self.get_hand_keypoints_cam(side)
        joints_21 = kps_25[:, EGODEX_25_TO_MANO_21, :]
        return joints_21, valid

    def get_task_description(self):
        """Get the task description for this episode."""
        episodes_path = os.path.join(self.data_root, "meta", "episodes.jsonl")
        with open(episodes_path, 'r', encoding='utf-8') as f:
            for line in f:
                ep = json.loads(line)
                if ep['episode_index'] == self.episode_idx:
                    return ep.get('task', '')
        return ''
