"""
ViTRA data utilities.

Loads VITRA lerobot format (parquet + mp4). VITRA data already uses MANO 21-joint
format, so no joint remapping is needed (unlike EgoDex 25→21).

Key difference from EgoDex: one hand may be entirely invalid throughout an episode.
The processor handles this gracefully — invalid hands get zero keypoints and
`hand_detected=False` for all frames.
"""

import json
import numpy as np
import os
import cv2
import av
import pyarrow.parquet as pq



def build_eef_frame_from_joints(joints, is_left=False):
    """
    Build EEF coordinate frame from MANO 21 joints in camera frame.
    Same convention as the other data sources.

    Args:
        joints: (T, 21, 3) camera-frame joint positions
        is_left: whether this is the left hand

    Returns:
        R_eef: (T, 3, 3) rotation matrices, columns = [X, Y, Z]
    """
    T = joints.shape[0]
    R_eef = np.zeros((T, 3, 3), dtype=np.float64)

    wrist = joints[:, 0, :]
    index_mcp = joints[:, 1, :]   # MANO index 1
    middle_mcp = joints[:, 5, :]  # MANO index 5
    pinky_mcp = joints[:, 13, :]  # MANO index 13

    for t in range(T):
        x_axis = middle_mcp[t] - wrist[t]
        x_norm = np.linalg.norm(x_axis)
        if x_norm < 1e-8:
            R_eef[t] = np.eye(3)
            continue
        x_axis /= x_norm

        palm_vec = pinky_mcp[t] - index_mcp[t]
        palm_norm = np.linalg.norm(palm_vec)
        if palm_norm < 1e-8:
            R_eef[t] = np.eye(3)
            continue
        palm_vec /= palm_norm

        y_raw = np.cross(x_axis, palm_vec)
        y_norm = np.linalg.norm(y_raw)
        if y_norm < 1e-8:
            R_eef[t] = np.eye(3)
            continue
        y_raw /= y_norm

        y_axis = -y_raw if is_left else y_raw
        z_axis = np.cross(x_axis, y_axis)
        z_axis /= (np.linalg.norm(z_axis) + 1e-12)

        R_eef[t, :, 0] = x_axis
        R_eef[t, :, 1] = y_axis
        R_eef[t, :, 2] = z_axis

    return R_eef


class VitraEpisode:
    """Load a single VITRA episode from lerobot format."""

    def __init__(self, data_root, episode_idx, chunk_idx=None, chunk_size=1000):
        self.data_root = data_root
        self.episode_idx = episode_idx
        if chunk_idx is None:
            chunk_idx = episode_idx // chunk_size
        self.chunk_idx = chunk_idx

        parquet_path = os.path.join(
            data_root, "data", f"chunk-{chunk_idx:03d}",
            f"episode_{episode_idx:06d}.parquet"
        )
        self.df = pq.read_table(parquet_path).to_pandas()
        self.T = len(self.df)

        self.video_path = os.path.join(
            data_root, "videos", f"chunk-{chunk_idx:03d}",
            "observation.image", f"episode_{episode_idx:06d}.mp4"
        )

    def load_video_frames(self):
        """Load all video frames. Returns (T, H, W, 3) BGR array."""
        container = av.open(self.video_path)
        frames = []
        for frame in container.decode(container.streams.video[0]):
            rgb = frame.to_ndarray(format='rgb24')
            frames.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        container.close()
        return np.stack(frames)

    def get_cam_intrinsics(self, frame_idx=0):
        return self.df.iloc[frame_idx]['observation.cam_intrinsics'].reshape(3, 3)

    def get_cam_extrinsics(self):
        """Parquet only has R_w2c and t_w2c; compute R_c2w and t_c2w from them."""
        R_w2c = np.stack([self.df.iloc[i]['observation.cam_extrinsics.R_w2c'].reshape(3, 3) for i in range(self.T)])
        t_w2c = np.stack([self.df.iloc[i]['observation.cam_extrinsics.t_w2c'].reshape(3) for i in range(self.T)])
        R_c2w = R_w2c.transpose(0, 2, 1)
        t_c2w = -np.einsum('tij,tj->ti', R_c2w, t_w2c)
        return R_w2c, t_w2c, R_c2w, t_c2w

    def get_hand_keypoints_cam(self, side='left'):
        """Get 21-joint hand keypoints in camera frame.

        Parquet has world-frame keypoints; transform to camera frame using R_w2c, t_w2c.
        VITRA already uses MANO 21-joint format (63 = 21x3).

        Returns:
            joints: (T, 21, 3)
            valid: (T,) bool
        """
        col_kp = f'observation.keypoints_{side}.world'
        col_valid = f'observation.valid_{side}'
        kps_world = np.stack([self.df.iloc[i][col_kp].reshape(21, 3) for i in range(self.T)])
        valid = np.array([self.df.iloc[i][col_valid] for i in range(self.T)], dtype=bool)

        R_w2c, t_w2c, _, _ = self.get_cam_extrinsics()
        kps_cam = np.zeros_like(kps_world)
        for i in range(self.T):
            kps_cam[i] = (R_w2c[i] @ kps_world[i].T).T + t_w2c[i]
        return kps_cam, valid

    def get_task_description(self):
        episodes_path = os.path.join(self.data_root, "meta", "episodes.jsonl")
        with open(episodes_path, 'r', encoding='utf-8') as f:
            for line in f:
                ep = json.loads(line)
                if ep['episode_index'] == self.episode_idx:
                    # Support both 'task' (str) and 'tasks' (list) formats
                    task = ep.get('task', '')
                    if not task:
                        tasks = ep.get('tasks', [])
                        task = tasks[0] if tasks else ''
                    return task
        return ''
