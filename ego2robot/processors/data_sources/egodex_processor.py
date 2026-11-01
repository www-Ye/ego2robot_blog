"""
EgoDexProcessor — base (data-specific) processor for EgoDex lerobot data.

Reads the EgoDex lerobot format:
  - parquet + mp4 (instead of raw folders with images + MANO npz)
  - already has 3D hand keypoints (no MANO needed)
  - uses Depth Anything 3 for depth estimation (EgoDex has no depth)

Outputs (per episode):
  - hand_processor/hand_data_left.npz   (hand_detected, kpts_2d, kpts_3d, eef_rot, frame_indices)
  - hand_processor/hand_data_right.npz
  - cam_extrinsics.npz                  (R_w2c, t_w2c, R_c2w, t_c2w, frame_indices)
  - cam_intrinsics.json                 (left: {fx, fy, cx, cy, new_w, new_h, ...})
  - video_L.mp4                         (resized RGB video)
  - video_rgb_imgs.mkv                  (same as video_L)
  - video_annot.mp4                     (2x2: bbox, SAM placeholders + left/right skeleton)
  - depth/                              (per-frame depth npz from DA3)
  - info.json                           (task description)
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
from ego2robot.processors.data_sources.egodex_helpers import (
    EgoDexEpisode,
    build_eef_frame_from_joints,
)
from ego2robot.utils.skeleton_utils import project_points_cam, draw_skeleton_2d

logger = logging.getLogger(__name__)


def _run_da3_depth(frames_bgr, da3_model_dir, device='cuda'):
    """
    Run Depth Anything 3 on a batch of BGR frames.

    Args:
        frames_bgr: list of (H, W, 3) BGR uint8 arrays
        da3_model_dir: path to DA3-LARGE-1.1 directory
        device: 'cuda' or 'cpu'

    Returns:
        depth_maps: list of (H, W) float32 depth maps (relative scale)
        scale, shift: float, global alignment params (set to 1.0, 0.0 = raw)
    """
    import torch
    from PIL import Image
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(da3_model_dir)
    model = model.to(device=device)

    # Convert BGR to PIL RGB
    pil_images = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames_bgr]

    # Run DA3 with stride-based sampling (every N frames, configurable)
    # stride=1 = all frames, stride=3 = every 3rd frame
    DA3_STRIDE = 3
    if DA3_STRIDE > 1 and len(pil_images) > DA3_STRIDE:
        sampled_indices = list(range(0, len(pil_images), DA3_STRIDE))
        sampled_images = [pil_images[i] for i in sampled_indices]
    else:
        sampled_indices = list(range(len(pil_images)))
        sampled_images = pil_images

    # Batch inference to avoid OOM on long episodes
    DA3_MAX_BATCH = 200
    if len(sampled_images) <= DA3_MAX_BATCH:
        prediction = model.inference(
            image=sampled_images,
            process_res=504,
            ref_view_strategy="middle",
        )
        da3_depths = prediction.depth
    else:
        depth_chunks = []
        for start in range(0, len(sampled_images), DA3_MAX_BATCH):
            chunk = sampled_images[start:start + DA3_MAX_BATCH]
            pred = model.inference(
                image=chunk,
                process_res=504,
                ref_view_strategy="middle",
            )
            depth_chunks.append(pred.depth)
            del pred
            torch.cuda.empty_cache()
        da3_depths = np.concatenate(depth_chunks, axis=0)

    # Interpolate depth for non-sampled frames (linear interpolation)
    H_orig, W_orig = frames_bgr[0].shape[:2]

    # Build O(1) lookup: sampled frame index → position in da3_depths
    idx_to_pos = {idx: pos for pos, idx in enumerate(sampled_indices)}

    all_depths = []
    for i in range(len(frames_bgr)):
        if i in idx_to_pos:
            d = da3_depths[idx_to_pos[i]]
        else:
            # Linear interpolation between bracketing sampled frames
            before = [s for s in sampled_indices if s <= i]
            after = [s for s in sampled_indices if s >= i]
            if before and after:
                s1, s2 = before[-1], after[0]
                if s1 == s2:
                    d = da3_depths[idx_to_pos[s1]]
                else:
                    d1 = da3_depths[idx_to_pos[s1]]
                    d2 = da3_depths[idx_to_pos[s2]]
                    alpha = (i - s1) / (s2 - s1)
                    d = (1 - alpha) * d1 + alpha * d2
            elif before:
                d = da3_depths[idx_to_pos[before[-1]]]
            else:
                d = da3_depths[idx_to_pos[after[0]]]

        # Resize depth to original frame size
        d_resized = cv2.resize(d.astype(np.float32), (W_orig, H_orig),
                               interpolation=cv2.INTER_LINEAR)
        all_depths.append(d_resized)

    # Clean up GPU memory
    del model
    torch.cuda.empty_cache()

    return all_depths


def _align_depth_with_hands(depth_maps, episode, sx, sy):
    """
    Align DA3 relative depth to metric scale using hand 3D keypoints.

    Returns:
        aligned_depths: list of (H, W) float32
        scale: float
        shift: float
    """
    T = len(depth_maps)
    gt_depths_all = []
    da3_depths_all = []

    for i in range(T):
        row = episode.df.iloc[i]
        K = row['observation.cam_intrinsics'].reshape(3, 3)
        K_scaled = K.copy()
        K_scaled[0, :] *= sx
        K_scaled[1, :] *= sy

        H, W = depth_maps[i].shape

        # Get w2c transform for this frame
        R_w2c_i = row['observation.cam_extrinsics.R_w2c'].reshape(3, 3)
        t_w2c_i = row['observation.cam_extrinsics.t_w2c'].reshape(3)

        for side in ['left', 'right']:
            valid = row[f'observation.valid_{side}']
            if not valid:
                continue
            kp_world = row[f'observation.keypoints_{side}.world'].reshape(25, 3)
            kp = (R_w2c_i @ kp_world.T).T + t_w2c_i  # world → cam
            pixels = project_points_cam(kp, K_scaled)

            for j in range(25):
                if not np.isfinite(pixels[j, 0]) or not np.isfinite(pixels[j, 1]):
                    continue
                u, v = int(round(pixels[j, 0])), int(round(pixels[j, 1]))
                if 0 <= u < W and 0 <= v < H:
                    gt_d = kp[j, 2]
                    da3_d = depth_maps[i][v, u]
                    if da3_d > 0 and gt_d > 0.01:
                        gt_depths_all.append(gt_d)
                        da3_depths_all.append(da3_d)

    if len(gt_depths_all) < 5:
        logger.warning("Too few hand-depth correspondences, using identity alignment")
        return depth_maps, 1.0, 0.0

    gt = np.array(gt_depths_all)
    da3 = np.array(da3_depths_all)

    A = np.stack([da3, np.ones_like(da3)], axis=1)
    result = np.linalg.lstsq(A, gt, rcond=None)
    s, b = result[0]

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


class EgoDexProcessor(BaseProcessor):
    """
    Data-specific base processor for EgoDex lerobot datasets.

    Base-stage processor for EgoDex data.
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
        # Skip camera intrinsics validation for EgoDex (we get them from parquet)
        self._egodex_data_root = cfg.egodex_data_root
        self._da3_model_dir = cfg.get("da3_model_dir",
            os.environ.get("DA3_MODEL_DIR", "/path/to/depth-anything-3/models/DA3-LARGE-1.1"))
        self._da3_enabled = cfg.get("da3_depth", True)
        self._fps = cfg.get("egodex_fps", 30)

        # Setup paths (override base behavior since EgoDex has different layout)
        self.project_folder = ""
        self.data_folder = cfg.data_root_dir  # dummy, not used directly
        self.processed_data_folder = os.path.join(cfg.processed_data_root_dir, cfg.demo_name)
        os.makedirs(self.processed_data_folder, exist_ok=True)

        # Build episode list
        self._build_episode_list(cfg)

    def _build_episode_list(self, cfg):
        """Scan the EgoDex dataset to build the list of episodes."""
        meta_path = os.path.join(self._egodex_data_root, "meta", "episodes.jsonl")
        all_episodes = []
        with open(meta_path, 'r', encoding='utf-8') as f:
            for line in f:
                ep = json.loads(line)
                all_episodes.append(str(ep['episode_index']))

        # Apply target_folders filter
        target = cfg.get("target_folders", None)
        if target is not None:
            if isinstance(target, str):
                target_list = [f.strip() for f in target.split(',')]
            else:
                target_list = [str(f) for f in target]
            all_episodes = [e for e in all_episodes if e in target_list]

        # Apply max_demos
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
        print(f"EgoDex episodes to process: {len(self.all_data_folders)}")

    def get_paths(self, data_path: str) -> Paths:
        p = Paths(data_path=Path(data_path), robot_name=self.cfg.robot)
        p.ensure_directories_exist()
        return p

    def process_one_demo(self, data_sub_folder: str) -> None:
        episode_idx = int(data_sub_folder)

        # Prepare output directory
        save_folder = os.path.join(self.processed_data_folder, str(data_sub_folder))
        os.makedirs(save_folder, exist_ok=True)
        paths = self.get_paths(save_folder)
        paths.ensure_directories_exist()

        print(f"  Processing EgoDex episode {episode_idx} ...")

        # 1. Load episode
        episode = EgoDexEpisode(self._egodex_data_root, episode_idx)
        T = episode.T

        # 2. Save info.json
        task_desc = episode.get_task_description()
        info = {"text": task_desc, "episode_index": episode_idx, "num_frames": T}
        with open(str(paths.info), 'w') as f:
            json.dump(info, f, indent=4, ensure_ascii=False)

        # 3. Camera intrinsics (from first frame, consistent across episode)
        K_orig = episode.get_cam_intrinsics(0)
        frames_bgr = episode.load_video_frames()  # (T, H, W, 3) BGR
        orig_h, orig_w = frames_bgr[0].shape[:2]

        if self.output_resize:
            new_h = self.output_resolution
            scale_h = new_h / orig_h
            new_w = int(orig_w * scale_h)
            # Ensure even dimensions
            new_w = new_w // 2 * 2
            new_h = new_h // 2 * 2
        else:
            new_h, new_w = orig_h, orig_w

        # Per-axis scale for intrinsics (accounts for even-rounding)
        sx = new_w / orig_w
        sy = new_h / orig_h

        K_scaled = K_orig.copy()
        K_scaled[0, :] *= sx
        K_scaled[1, :] *= sy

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

        # 4. Generate resized video_L.mp4 and video_rgb_imgs.mkv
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
            print("  Running Depth Anything 3 for depth estimation ...")
            raw_depths = _run_da3_depth(resized_frames, self._da3_model_dir)

            # Align with hand keypoints
            aligned_depths, depth_scale, depth_shift = _align_depth_with_hands(
                raw_depths, episode, sx, sy
            )

            # Save per-frame depth as npz
            for i, d in enumerate(aligned_depths):
                np.savez(os.path.join(depth_dir, f"{i:06d}.npz"), depth=d.astype(np.float32))
            print(f"  Saved {len(aligned_depths)} depth maps to {depth_dir}")
        else:
            print("  DA3 depth disabled, skipping depth estimation")

        # Update paths.depth_path to point to the depth dir
        # (no symlink needed, depth is generated in-place)

        # 6. Hand data: convert EgoDex 25 → MANO 21, compute EEF
        paths.hand_processor.mkdir(parents=True, exist_ok=True)

        for side in ['left', 'right']:
            joints_21, valid = episode.get_hand_keypoints_mano21_cam(side)

            # Compute 2D projections
            kpts_2d = np.zeros((T, 21, 2), dtype=np.int32)
            for i in range(T):
                if valid[i]:
                    uv = project_points_cam(joints_21[i], K_scaled)
                    kpts_2d[i] = np.round(uv).astype(np.int32)

            # Build EEF frame
            R_eef = build_eef_frame_from_joints(joints_21, is_left=(side == 'left'))

            frame_indices = np.arange(T, dtype=np.int64)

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
                 frame_indices=np.arange(T, dtype=np.int64))

        # 8. Generate 2x2 annotated video
        #    Top-left: bbox | Top-right: SAM seg | Bottom-left: left hand | Bottom-right: right hand
        out_video_annot = cv2.VideoWriter(str(paths.video_annot), fourcc, self._fps, (new_w * 2, new_h * 2))

        joints_left_21, valid_left = episode.get_hand_keypoints_mano21_cam('left')
        joints_right_21, valid_right = episode.get_hand_keypoints_mano21_cam('right')
        R_eef_left = build_eef_frame_from_joints(joints_left_21, is_left=True)
        R_eef_right = build_eef_frame_from_joints(joints_right_21, is_left=False)

        kpts_2d_left = np.zeros((T, 21, 2), dtype=np.int32)
        kpts_2d_right = np.zeros((T, 21, 2), dtype=np.int32)
        for i in range(T):
            if valid_left[i]:
                kpts_2d_left[i] = np.round(project_points_cam(joints_left_21[i], K_scaled)).astype(np.int32)
            if valid_right[i]:
                kpts_2d_right[i] = np.round(project_points_cam(joints_right_21[i], K_scaled)).astype(np.int32)

        cap_bbox = cv2.VideoCapture(str(paths.video_bboxes)) if os.path.exists(str(paths.video_bboxes)) else None
        cap_sam = cv2.VideoCapture(str(paths.video_sam_arm)) if os.path.exists(str(paths.video_sam_arm)) else None

        for i in range(T):
            img = resized_frames[i]

            # Top-left: bbox (or black if not yet available)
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
            if valid_left[i]:
                draw_skeleton_2d(img_left, kpts_2d_left[i], color=(255, 0, 0))
                thumb_tip = joints_left_21[i, 20, :]
                index_tip = joints_left_21[i, 4, :]
                width_l = np.linalg.norm(thumb_tip - index_tip)
                self.draw_eef_on_image_camframe(
                    img=img_left,
                    ee_pt_cam=joints_left_21[i, 0, :],
                    ee_ori_cam=R_eef_left[i],
                    K=K_scaled,
                    color=(0, 128, 255),
                    hand_side="left",
                    ee_width=width_l,
                    axis_length=0.05,
                    is_detected=True,
                    text_y_offset=25,
                )

            # Bottom-right: right hand skeleton + EEF
            img_right = img.copy()
            if valid_right[i]:
                draw_skeleton_2d(img_right, kpts_2d_right[i], color=(0, 0, 255))
                thumb_tip = joints_right_21[i, 20, :]
                index_tip = joints_right_21[i, 4, :]
                width_r = np.linalg.norm(thumb_tip - index_tip)
                self.draw_eef_on_image_camframe(
                    img=img_right,
                    ee_pt_cam=joints_right_21[i, 0, :],
                    ee_ori_cam=R_eef_right[i],
                    K=K_scaled,
                    color=(255, 128, 0),
                    hand_side="right",
                    ee_width=width_r,
                    axis_length=0.05,
                    is_detected=True,
                    text_y_offset=25,
                )

            top_row = np.hstack((frame_bbox, frame_sam))
            bottom_row = np.hstack((img_left, img_right))
            annot = np.vstack((top_row, bottom_row)).astype(np.uint8)
            out_video_annot.write(annot)

        out_video_annot.release()
        if cap_bbox: cap_bbox.release()
        if cap_sam: cap_sam.release()
        self.ensure_h264(paths.video_annot)

        print(f"  ✅ EgoDex episode {episode_idx} processed successfully")
