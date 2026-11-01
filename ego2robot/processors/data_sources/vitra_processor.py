"""
VitraProcessor — base (data-specific) processor for VITRA lerobot data.

Similar to EgoDexProcessor but:
  - VITRA already uses MANO 21-joint format (no 25→21 mapping needed)
  - One hand may be entirely invalid throughout an episode
  - Different datasets have different FPS and resolutions
  - Uses Depth Anything 3 for depth estimation (no original depth)

Handles single-hand episodes: when one hand is fully invalid, it still
produces hand_data_{side}.npz with hand_detected=False for all frames,
so downstream stages (action, smoothing, robot_inpaint) can gracefully
skip that hand or run single-arm mode.
"""

import os
import json
import logging
import numpy as np
import cv2
from pathlib import Path

from omegaconf import DictConfig

from ego2robot.processors.base_processor import BaseProcessor
from ego2robot.processors.paths import Paths
from ego2robot.processors.data_sources.vitra_helpers import (
    VitraEpisode,
    build_eef_frame_from_joints,
)
from ego2robot.utils.skeleton_utils import project_points_cam, draw_skeleton_2d

logger = logging.getLogger(__name__)


class VitraProcessor(BaseProcessor):
    """
    Data-specific base processor for VITRA lerobot datasets.
    Supports all 5 VITRA sub-datasets (ssv2, egoexo4d, ego4d_*, epic).
    """

    @staticmethod
    def check_exists(data_sub_folder: str, cfg=None) -> bool:
        if cfg is None:
            return False
        save = os.path.join(cfg.get("processed_data_root_dir", "."),
                            cfg.get("demo_name", ""),
                            str(data_sub_folder))
        return (
            os.path.exists(os.path.join(save, "info.json"))
            and os.path.exists(os.path.join(save, "cam_extrinsics.npz"))
            and os.path.exists(os.path.join(save, "hand_processor", "hand_data_left.npz"))
            and os.path.exists(os.path.join(save, "hand_processor", "hand_data_right.npz"))
        )

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self._apply_config(cfg)

        self._lerobot_data_root = cfg.lerobot_data_root
        self._da3_model_dir = cfg.get("da3_model_dir",
            os.environ.get("DA3_MODEL_DIR", "/path/to/depth-anything-3/models/DA3-LARGE-1.1"))
        self._da3_enabled = cfg.get("da3_depth", True)

        self.project_folder = ""
        self.data_folder = cfg.data_root_dir
        self.processed_data_folder = os.path.join(cfg.processed_data_root_dir, cfg.demo_name)
        os.makedirs(self.processed_data_folder, exist_ok=True)

        # Read FPS and chunk_size from the dataset's info.json
        info_path = os.path.join(self._lerobot_data_root, "meta", "info.json")
        with open(info_path, 'r') as f:
            info = json.load(f)
        self._fps = info.get('fps', 30)
        self._chunk_size = info.get('chunks_size', 1000)

        # Episode list built lazily — not needed in worker processes

    def _build_episode_list(self, cfg):
        """Build list of episodes to process."""
        meta_path = os.path.join(self._lerobot_data_root, "meta", "episodes.jsonl")
        all_episodes = []
        with open(meta_path, 'r', encoding='utf-8') as f:
            for line in f:
                ep = json.loads(line)
                all_episodes.append(str(ep['episode_index']))

        target = cfg.get("target_folders", None)
        if target is not None:
            if isinstance(target, str):
                target_list = [f.strip() for f in target.split(',')]
            else:
                target_list = [str(f) for f in target]
            all_episodes = [e for e in all_episodes if e in target_list]

        max_demos = cfg.get("max_demos", None)
        if max_demos is not None:
            all_episodes = all_episodes[:int(max_demos)]

        # Apply demo_range (same logic as BaseProcessor)
        demo_range = cfg.get("demo_range", None)
        if demo_range is not None:
            range_str = str(demo_range).strip()
            if "-" in range_str:
                parts = range_str.split("-", 1)
                start = int(parts[0]) if parts[0] else 0
                end = int(parts[1]) if parts[1] else len(all_episodes)
                all_episodes = all_episodes[start:end]
                print(f"  demo_range={range_str} → index [{start}:{end}], {len(all_episodes)} episodes")

        # Apply exclude_demos (same logic as BaseProcessor)
        exclude_demos = cfg.get("exclude_demos", None)
        if exclude_demos is not None:
            if isinstance(exclude_demos, str):
                exclude_set = {f.strip() for f in exclude_demos.split(',')}
            else:
                exclude_set = {str(f) for f in exclude_demos}
            before = len(all_episodes)
            all_episodes = [e for e in all_episodes if e not in exclude_set]
            excluded = before - len(all_episodes)
            if excluded:
                print(f"  exclude_demos: removed {excluded} episodes, {len(all_episodes)} remaining")

        self.all_data_folders = all_episodes
        print(f"VITRA episodes to process: {len(self.all_data_folders)} (fps={self._fps})")

    def get_paths(self, data_path: str) -> Paths:
        p = Paths(data_path=Path(data_path), robot_name=self.cfg.robot)
        p.ensure_directories_exist()
        return p

    def process_one_demo(self, data_sub_folder: str) -> None:
        episode_idx = int(data_sub_folder)

        save_folder = os.path.join(self.processed_data_folder, str(data_sub_folder))
        os.makedirs(save_folder, exist_ok=True)
        paths = self.get_paths(save_folder)
        paths.ensure_directories_exist()

        print(f"  Processing VITRA episode {episode_idx} ...")

        # 1. Load episode
        episode = VitraEpisode(
            self._lerobot_data_root, episode_idx,
            chunk_size=self._chunk_size,
        )
        T = episode.T

        # 2. Save info.json
        task_desc = episode.get_task_description()
        info = {"text": task_desc, "episode_index": episode_idx, "num_frames": T}
        with open(str(paths.info), 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=4, ensure_ascii=False)

        # 3. Camera intrinsics
        K_orig = episode.get_cam_intrinsics(0)
        frames_bgr = episode.load_video_frames()
        orig_h, orig_w = frames_bgr[0].shape[:2]

        if self.output_resize:
            new_h = self.output_resolution
            scale_h = new_h / orig_h
            new_w = int(orig_w * scale_h)
            # Ensure even dimensions (required by video codecs and some processors)
            new_w = new_w // 2 * 2
            new_h = new_h // 2 * 2
        else:
            new_h, new_w = orig_h, orig_w

        # Compute per-axis scale factors for intrinsics
        # cv2.resize maps the full orig image onto the full new image,
        # so fx/cx scale by new_w/orig_w, fy/cy scale by new_h/orig_h
        sx = new_w / orig_w
        sy = new_h / orig_h

        K_scaled = K_orig.copy()
        K_scaled[0, :] *= sx   # fx, 0, cx
        K_scaled[1, :] *= sy   # 0, fy, cy

        intrinsics_dict = {
            "left": {
                "fx": float(K_scaled[0, 0]),
                "fy": float(K_scaled[1, 1]),
                "cx": float(K_scaled[0, 2]),
                "cy": float(K_scaled[1, 2]),
                "new_w": new_w,
                "new_h": new_h,
                "orig_w": orig_w,
                "orig_h": orig_h,
                "disto": [0.0] * 12,
                "h_fov": 0.0,
                "v_fov": 0.0,
                "d_fov": 0.0,
                "fps": self._fps,
            }
        }
        with open(str(paths.cam_intrinsics), 'w') as f:
            json.dump(intrinsics_dict, f, indent=4)

        # 4. Resize video
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_video_left = cv2.VideoWriter(str(paths.video_left), fourcc, self._fps, (new_w, new_h))
        out_video_rgb = cv2.VideoWriter(str(paths.video_rgb_imgs), fourcc, self._fps, (new_w, new_h))

        resized_frames = []
        for i in range(T):
            frame = frames_bgr[i]
            if self.output_resize:
                frame = cv2.resize(frame, (new_w, new_h))
            resized_frames.append(frame)
            out_video_left.write(frame)
            out_video_rgb.write(frame)
        out_video_left.release()
        out_video_rgb.release()

        # 5. Depth estimation via DA3
        depth_dir = os.path.join(save_folder, "depth")
        os.makedirs(depth_dir, exist_ok=True)

        if self._da3_enabled:
            print("  Running DA3 depth estimation ...")
            from ego2robot.processors.data_sources.egodex_processor import _run_da3_depth
            raw_depths = _run_da3_depth(resized_frames, self._da3_model_dir)

            # Align with hand keypoints (only use valid hands)
            aligned_depths, _, _ = self._align_depth_with_hands(
                raw_depths, episode, sx, sy, new_h, new_w
            )
            for i, d in enumerate(aligned_depths):
                np.savez(os.path.join(depth_dir, f"{i:06d}.npz"), depth=d.astype(np.float32))
            print(f"  Saved {len(aligned_depths)} depth maps")

        # 6. Hand data — handle single-hand episodes
        paths.hand_processor.mkdir(parents=True, exist_ok=True)
        frame_indices = np.arange(T, dtype=np.int64)

        hand_data_for_annot = {}  # for visualization later

        for side in ['left', 'right']:
            joints_21, valid = episode.get_hand_keypoints_cam(side)

            # Check if this hand has ANY valid frames
            any_valid = valid.any()

            if any_valid:
                # Compute 2D projections
                kpts_2d = np.zeros((T, 21, 2), dtype=np.int32)
                for i in range(T):
                    if valid[i]:
                        uv = project_points_cam(joints_21[i], K_scaled)
                        kpts_2d[i] = np.round(uv).astype(np.int32)
                R_eef = build_eef_frame_from_joints(joints_21, is_left=(side == 'left'))
            else:
                # Entirely invalid hand — zero everything
                print(f"  {side} hand: fully invalid (all frames), filling with zeros")
                kpts_2d = np.zeros((T, 21, 2), dtype=np.int32)
                R_eef = np.tile(np.eye(3), (T, 1, 1))

            hand_data_for_annot[side] = {
                'joints_21': joints_21, 'valid': valid, 'kpts_2d': kpts_2d, 'R_eef': R_eef,
            }

            npz_path = getattr(paths, f'hand_data_{side}')
            np.savez(npz_path,
                     hand_detected=valid,
                     kpts_2d=kpts_2d,
                     kpts_3d=joints_21.astype(np.float64),
                     frame_indices=frame_indices,
                     eef_rot=R_eef.astype(np.float64))

        # 7. Camera extrinsics
        R_w2c, t_w2c, R_c2w, t_c2w = episode.get_cam_extrinsics()
        np.savez(str(paths.cam_extrinsics),
                 R_w2c=R_w2c, t_w2c=t_w2c,
                 R_c2w=R_c2w, t_c2w=t_c2w,
                 frame_indices=frame_indices)

        # 8. Annotated 2x2 video
        #    Top-left: bbox | Top-right: SAM seg | Bottom-left: left hand | Bottom-right: right hand
        out_video_annot = cv2.VideoWriter(str(paths.video_annot), fourcc, self._fps, (new_w * 2, new_h * 2))

        cap_bbox = cv2.VideoCapture(str(paths.video_bboxes)) if os.path.exists(str(paths.video_bboxes)) else None
        cap_sam = cv2.VideoCapture(str(paths.video_sam_arm)) if os.path.exists(str(paths.video_sam_arm)) else None

        for i in range(T):
            img = resized_frames[i]

            # Top-left: bbox (or original with frame info if bbox not yet available)
            frame_bbox = np.zeros_like(img)
            if cap_bbox and cap_bbox.isOpened():
                ret_bbox, f_bbox = cap_bbox.read()
                if ret_bbox:
                    frame_bbox = cv2.resize(f_bbox, (new_w, new_h)) if f_bbox.shape[:2] != (new_h, new_w) else f_bbox

            # Top-right: SAM arm segmentation (or black if not yet available)
            frame_sam = np.zeros_like(img)
            if cap_sam and cap_sam.isOpened():
                ret_sam, f_sam = cap_sam.read()
                if ret_sam:
                    frame_sam = cv2.resize(f_sam, (new_w, new_h)) if f_sam.shape[:2] != (new_h, new_w) else f_sam

            # Bottom-left: left hand skeleton + EEF
            img_left = img.copy()
            hd = hand_data_for_annot['left']
            if hd['valid'][i]:
                draw_skeleton_2d(img_left, hd['kpts_2d'][i], color=(255, 0, 0))
                thumb_tip = hd['joints_21'][i, 20, :]
                index_tip = hd['joints_21'][i, 4, :]
                width_l = np.linalg.norm(thumb_tip - index_tip)
                self.draw_eef_on_image_camframe(
                    img=img_left, ee_pt_cam=hd['joints_21'][i, 0, :],
                    ee_ori_cam=hd['R_eef'][i], K=K_scaled,
                    color=(0, 128, 255), hand_side="left",
                    ee_width=width_l, axis_length=0.05,
                    is_detected=True, text_y_offset=25,
                )

            # Bottom-right: right hand skeleton + EEF
            img_right = img.copy()
            hd = hand_data_for_annot['right']
            if hd['valid'][i]:
                draw_skeleton_2d(img_right, hd['kpts_2d'][i], color=(0, 0, 255))
                thumb_tip = hd['joints_21'][i, 20, :]
                index_tip = hd['joints_21'][i, 4, :]
                width_r = np.linalg.norm(thumb_tip - index_tip)
                self.draw_eef_on_image_camframe(
                    img=img_right, ee_pt_cam=hd['joints_21'][i, 0, :],
                    ee_ori_cam=hd['R_eef'][i], K=K_scaled,
                    color=(255, 128, 0), hand_side="right",
                    ee_width=width_r, axis_length=0.05,
                    is_detected=True, text_y_offset=25,
                )

            top_row = np.hstack((frame_bbox, frame_sam))
            bottom_row = np.hstack((img_left, img_right))
            annot = np.vstack((top_row, bottom_row)).astype(np.uint8)
            out_video_annot.write(annot)

        out_video_annot.release()
        if cap_bbox: cap_bbox.release()
        if cap_sam: cap_sam.release()
        self.ensure_h264(paths.video_annot)
        print(f"  ✅ VITRA episode {episode_idx} processed successfully")

    def _align_depth_with_hands(self, depth_maps, episode, sx, sy, new_h, new_w):
        """Align DA3 depth using valid hand keypoints."""
        T = len(depth_maps)
        gt_all, da3_all = [], []

        for i in range(T):
            row = episode.df.iloc[i]
            K = row['observation.cam_intrinsics'].reshape(3, 3)
            K_s = K.copy()
            K_s[0, :] *= sx
            K_s[1, :] *= sy

            # Get w2c transform for this frame
            R_w2c_i = row['observation.cam_extrinsics.R_w2c'].reshape(3, 3)
            t_w2c_i = row['observation.cam_extrinsics.t_w2c'].reshape(3)

            for side in ['left', 'right']:
                if not row[f'observation.valid_{side}']:
                    continue
                kp_world = row[f'observation.keypoints_{side}.world'].reshape(21, 3)
                kp = (R_w2c_i @ kp_world.T).T + t_w2c_i  # world → cam
                pixels = project_points_cam(kp, K_s)
                for j in range(21):
                    u, v = int(round(pixels[j, 0])), int(round(pixels[j, 1]))
                    if 0 <= u < new_w and 0 <= v < new_h:
                        gt_d = kp[j, 2]
                        da3_d = depth_maps[i][v, u]
                        if da3_d > 0 and gt_d > 0.01:
                            gt_all.append(gt_d)
                            da3_all.append(da3_d)

        if len(gt_all) < 5:
            print(f"  Depth alignment: only {len(gt_all)} correspondences, using identity")
            return depth_maps, 1.0, 0.0

        gt = np.array(gt_all)
        da3 = np.array(da3_all)

        # Try linear fit: gt = s * da3 + b
        A = np.stack([da3, np.ones_like(da3)], axis=1)
        s, b = np.linalg.lstsq(A, gt, rcond=None)[0]

        # Sanity check: negative scale means the fit degenerated
        # (DA3 depth range too narrow at keypoints). Fall back to median ratio.
        if s <= 0 or np.isnan(s) or np.isinf(s):
            with np.errstate(divide='ignore', invalid='ignore'):
                s = float(np.nanmedian(gt / da3))
            if np.isnan(s) or np.isinf(s):
                s = 1.0
            b = 0.0
            rmse = np.sqrt(np.mean((gt - s * da3) ** 2))
            print(f"  Depth alignment (median ratio fallback): scale={s:.4f}, shift=0, RMSE={rmse:.4f}m, N={len(gt)}")
        else:
            rmse = np.sqrt(np.mean((gt - (s * da3 + b)) ** 2))
            print(f"  Depth alignment: scale={s:.4f}, shift={b:.4f}, RMSE={rmse:.4f}m, N={len(gt)}")

        aligned = [s * d + b for d in depth_maps]
        return aligned, s, b
