"""
Action Processor Module

This module processes hand motion capture data and converts it into robot-executable actions.
It handles both single-arm and bimanual robotic setups, converting detected hand keypoints
into end-effector positions, orientations, and gripper widths that can be used for robot control.

Key Features:
- Converts hand keypoints from camera frame to robot frame
- Supports both unconstrained and physically constrained hand models
- Handles missing hand detections with interpolation
- Processes bimanual data with union-based frame selection
- Generates neutral poses when no hand data is available

The processor follows this pipeline:
1. Load hand sequence data (keypoints, detection flags)
2. Convert keypoints to robot coordinate frame
3. Apply hand model constraints (optional)
4. Extract end-effector poses and gripper states
5. Refine actions to handle missing detections
6. Save processed actions for robot execution
"""

import os
import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass
import logging
import cv2
from scipy.spatial.transform import Rotation

from ego2robot.processors.base_processor import BaseProcessor
from ego2robot.processors.ego2robot_data import HandSequence
from ego2robot.processors.paths import Paths
from ego2robot.utils.hand import get_list_finger_pts_from_skeleton

logger = logging.getLogger(__name__)

@dataclass
class EEActions:
    """
    Container for bimanual end-effector action data.

    This dataclass holds the processed robot actions for a sequence of timesteps,
    including 3D positions, 3D orientations, and gripper opening widths.

    Attributes:
        ee_pts (np.ndarray): End-effector positions, shape (N, 3) in robot frame coordinates
        ee_oris (np.ndarray): End-effector orientations as rotation matrices, shape (N, 3, 3)
        ee_widths (np.ndarray): Gripper opening widths in meters, shape (N,)
    """
    ee_pts: np.ndarray      # End-effector positions (N, 3)
    ee_oris: np.ndarray     # End-effector orientations (N, 3, 3) as rotation matrices
    ee_widths: np.ndarray   # Gripper widths (N,)

class ActionProcessor(BaseProcessor):
    """
    Processor for converting hand motion capture data into robot-executable actions.

    This class handles the complete pipeline from raw hand keypoints to refined robot actions.
    It supports both single-arm and bimanual robotic setups, with intelligent handling of
    missing hand detections and physically realistic constraints.

    The processor can operate in different modes:
    - Single arm: Processes only left or right hand data
    - Bimanual: Processes both hands with union-based frame selection

    Key processing steps:
    1. Load hand sequences with 3D keypoints and detection flags
    2. Transform keypoints from camera frame to robot frame
    3. Fit hand model (optionally with physical constraints)
    4. Extract end-effector poses and gripper states
    5. Refine actions using last-valid-value interpolation
    6. Generate neutral poses for undetected periods

    Attributes:
        dt (float): Time delta between frames (1/15 seconds for 15Hz processing)
        bimanual_setup (str): Setup type ("single_arm", "shoulders", etc.)
        target_hand (str): Which hand to process in single-arm mode ("left"/"right")
        constrained_hand (bool): Whether to use physically constrained hand model
        T_cam2robot (np.ndarray): 4x4 transformation matrix from camera to robot frame
    """

    @staticmethod
    def check_exists(data_sub_folder, cfg):
        root = cfg.get('processed_data_root_dir', '.') if cfg is not None else '.'
        demo_name = cfg.get('demo_name', '') if cfg is not None else ''
        save = os.path.join(root, demo_name, str(data_sub_folder), 'action_processor')
        return os.path.exists(os.path.join(save, 'actions_left.npz')) and \
               os.path.exists(os.path.join(save, 'actions_right.npz'))

    def __init__(self, args):
        self.dt = 1/15
        self.fps = 30.0
        self.grasp_finger_mode = getattr(args, 'grasp_finger_mode', 'index_middle')
        self.known_intrinsics = getattr(args, 'known_intrinsics', False)

        # 关键点索引映射：egodex/MANO 顺序与 HandModel/VITRA 顺序不同
        # HandModel/VITRA: 0=wrist, 1-4=thumb, 5-8=index, 9-12=middle, 13-16=ring, 17-20=pinky
        # EgoDex/MANO:     0=wrist, 1-4=index, 5-8=middle, 9-12=ring, 13-16=pinky, 17-20=thumb
        is_egodex = getattr(args, 'egodex_data_root', None) is not None
        if is_egodex:
            self.KPT_THUMB_TIP = 20
            self.KPT_INDEX_TIP = 4
            self.KPT_MIDDLE_TIP = 8
        else:
            self.KPT_THUMB_TIP = 4
            self.KPT_INDEX_TIP = 8
            self.KPT_MIDDLE_TIP = 12

        super().__init__(args)

    def _extract_human_grasp_metrics(self, kpts_3d: np.ndarray, is_left: bool, finger_mode: str = "index_middle") -> tuple:
        WRIST = 0

        wrist = kpts_3d[:, WRIST, :]
        index_tip = kpts_3d[:, self.KPT_INDEX_TIP, :]
        middle_tip = kpts_3d[:, self.KPT_MIDDLE_TIP, :]

        # 1. 虚拟长指与真实抓取中心
        if finger_mode == "index_only":
            virtual_finger = index_tip
            thumb_tip = kpts_3d[:, self.KPT_THUMB_TIP, :]
            thumb_pad = kpts_3d[:, self.KPT_THUMB_TIP - 1, :]
            grasp_centers = (thumb_tip + index_tip) / 2.0
        else:  # "index_middle" — 食指权重 0.7，中指权重 0.3
            virtual_finger = 0.7 * index_tip + 0.3 * middle_tip
            thumb_ref = kpts_3d[:, self.KPT_THUMB_TIP, :]
            grasp_centers = (thumb_ref + virtual_finger) / 2.0

        # 2. 真实 Z 轴与物理宽度（用纯指尖连线方向，与 jaw line 对齐）
        if finger_mode == "index_only":
            z_ref = kpts_3d[:, self.KPT_THUMB_TIP, :]
        else:
            z_ref = thumb_ref
        if is_left:
            z_axes_raw = virtual_finger - z_ref
        else:
            z_axes_raw = z_ref - virtual_finger
        human_widths = np.linalg.norm(z_axes_raw, axis=1)
        z_axes = z_axes_raw / (human_widths[:, np.newaxis] + 1e-8)

        # 3. 前向基准
        if finger_mode == "index_only":
            v1 = thumb_tip - thumb_pad
            v2 = index_tip - thumb_pad
            palm_normal = np.cross(v1, v2)
            if is_left:
                forward_raw = np.cross(z_axes, palm_normal)
            else:
                forward_raw = np.cross(palm_normal, z_axes)
        else:
            forward_raw = virtual_finger - wrist

        return grasp_centers, z_axes, human_widths, forward_raw

    @staticmethod
    def _build_universal_gripper_frame(
        grasp_centers: np.ndarray,
        z_axes: np.ndarray,
        forward_raw: np.ndarray,
        hand_detected: np.ndarray,
        human_widths: np.ndarray = None,
        width_freeze_threshold: float = 0.01,
    ) -> np.ndarray:
        T = grasp_centers.shape[0]
        R_eef = np.zeros((T, 3, 3), dtype=np.float64)
        last_valid_R = np.eye(3)

        for t in range(T):
            if not hand_detected[t]:
                R_eef[t] = last_valid_R
                continue

            # 小宽度冻结：拇指食指交错/几乎重合时 Z 轴方向不稳定
            if human_widths is not None and human_widths[t] < width_freeze_threshold:
                R_eef[t] = last_valid_R
                continue

            z_axis = z_axes[t]
            f_raw = forward_raw[t]

            # 步骤 1: Z 叉乘 前向基准 = Y 轴
            y_raw = np.cross(z_axis, f_raw)
            y_norm = np.linalg.norm(y_raw)

            if y_norm < 1e-3: # 防止奇异点(Z和前向平行)
                R_eef[t] = last_valid_R
                continue
            y_axis = y_raw / y_norm

            # 步骤 2: Y 叉乘 Z = X 轴 (绝对正交的向前方向)
            x_axis = np.cross(y_axis, z_axis)
            x_axis = x_axis / np.linalg.norm(x_axis)

            # 填入旋转矩阵
            R_t = np.column_stack([x_axis, y_axis, z_axis])
            R_eef[t] = R_t
            last_valid_R = R_t

        return R_eef


    def process_one_demo(self, data_sub_folder: str) -> None:
        """
        Process a single demonstration recording into robot actions.

        This is the main entry point for processing one demo. It handles both
        single-arm and bimanual processing modes, loading the raw hand data,
        converting it to robot actions, and saving the results.

        Args:
            data_sub_folder (str): Path to the folder containing this demo's data
        """
        save_folder = self.get_save_folder(data_sub_folder)
        paths = self.get_paths(save_folder)

        # Load hand sequence data for both hands
        left_sequence, right_sequence = self._load_sequences(paths)

        # ====================== 加载逐帧外参 ======================
        self.per_frame_extrinsics = self._load_per_frame_extrinsics(paths)
        # ================================================================

        # ====================== 加载相机内参（供 outlier filter 使用）=====
        self._K = None
        self._img_w = 0
        self._img_h = 0
        try:
            result = self._load_camera_intrinsics(paths)
            if result is not None:
                K, intrinsics_dict = result
                self._K = K
                self._img_w = intrinsics_dict["new_w"]
                self._img_h = intrinsics_dict["new_h"]
                self.fps = intrinsics_dict["fps"]
        except Exception:
            pass
        # ================================================================

        # Handle single-arm processing mode
        if self.bimanual_setup == "single_arm":
            self._process_single_arm(left_sequence, right_sequence, paths)
        else:
            self._process_bimanual(left_sequence, right_sequence, paths)

    def _process_single_arm(self, left_sequence: HandSequence, right_sequence: HandSequence, paths) -> None:
        """Process single-arm setup with one target hand."""
        # Select target hand based on configuration
        target_sequence = left_sequence if self.target_hand == "left" else right_sequence

        hand_valid_world = None
        # ====================== 分支处理 ======================
        if self.per_frame_extrinsics is not None:
            target_actions, hand_valid_world = self._process_hand_sequence_with_extrinsics(
                target_sequence, self.per_frame_extrinsics, is_left=(self.target_hand == "left"))
        else:
            target_actions = self._process_hand_sequence(target_sequence, self.T_cam2robot,
                                                          is_left=(self.target_hand == "left"))
        # =============================================================

        # 保留全部帧，用 hand_detected 标记有效性，而不是跳帧
        T = len(target_sequence.hand_detected)
        union_indices = np.arange(T)

        # Refine actions to handle missing detections
        target_actions_refined = self._refine_actions(
            target_sequence, target_actions, union_indices, self.target_hand,
            hand_valid_world=hand_valid_world)

        # Save results for the selected hand only
        hvw_left = hand_valid_world if self.target_hand == "left" else None
        hvw_right = hand_valid_world if self.target_hand == "right" else None

        if self.target_hand == "left":
            self._save_results(paths, union_indices=union_indices, left_actions=target_actions_refined,
                               hand_valid_world_left=hvw_left)
        else:
            self._save_results(paths, union_indices=union_indices, right_actions=target_actions_refined,
                               hand_valid_world_right=hvw_right)

        # ====================== 可视化 ======================
        viz_extrinsics = self.per_frame_extrinsics
        if viz_extrinsics is not None:
            K, intrinsics_dict = self._load_camera_intrinsics(paths)
            self.fps = intrinsics_dict["fps"]
            if K is not None:
                group = {self.target_hand: {
                    "ee_pts": target_actions_refined.ee_pts,
                    "ee_oris": target_actions_refined.ee_oris,
                    "ee_widths": target_actions_refined.ee_widths,
                }}
                sequences_dict = {self.target_hand: target_sequence}

                output_path = os.path.join(
                    str(paths.action_processor), "video_action_overlay.mp4")

                self.visualize_eef_overlay(
                    video_path=str(paths.video_rgb_imgs),
                    output_path=output_path,
                    K=K,
                    extrinsics=viz_extrinsics,
                    union_indices=union_indices,
                    data_groups=[group],
                    group_labels=["ACTION"],
                    sequences=sequences_dict,
                )
        # ===========================================================

    def _process_bimanual(self, left_sequence: HandSequence, right_sequence: HandSequence, paths) -> None:
        """Process bimanual setup with both hands."""
        hvw_left = None
        hvw_right = None
        # ====================== 分支处理 ======================
        if self.per_frame_extrinsics is not None:
            left_actions, hvw_left = self._process_hand_sequence_with_extrinsics(
                left_sequence, self.per_frame_extrinsics, is_left=True)
            right_actions, hvw_right = self._process_hand_sequence_with_extrinsics(
                right_sequence, self.per_frame_extrinsics, is_left=False)
        else:
            # Process both hand sequences
            left_actions = self._process_hand_sequence(left_sequence, self.T_cam2robot, is_left=True)
            right_actions = self._process_hand_sequence(right_sequence, self.T_cam2robot, is_left=False)
        # =============================================================

        # 保留全部帧，用 hand_detected 标记有效性，而不是跳帧
        T = max(len(left_sequence.hand_detected), len(right_sequence.hand_detected))
        union_indices = np.arange(T)

        # Refine actions for both hands using the union indices
        left_actions_refined = self._refine_actions(
            left_sequence, left_actions, union_indices, "left",
            hand_valid_world=hvw_left)
        right_actions_refined = self._refine_actions(
            right_sequence, right_actions, union_indices, "right",
            hand_valid_world=hvw_right)

        # Save results for both hands
        self._save_results(paths, union_indices, left_actions_refined, right_actions_refined,
                           hand_valid_world_left=hvw_left, hand_valid_world_right=hvw_right)

        # ==================== 可视化 ====================
        viz_extrinsics = self.per_frame_extrinsics
        if viz_extrinsics is None and hasattr(self, 'T_cam2robot'):
            R_c2w = self.T_cam2robot[:3, :3]
            t_c2w = self.T_cam2robot[:3, 3]
            R_w2c = R_c2w.T
            t_w2c = -R_w2c @ t_c2w
            cap = cv2.VideoCapture(str(paths.video_rgb_imgs))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            viz_extrinsics = {
                'R_w2c': np.tile(R_w2c, (n, 1, 1)),
                't_w2c': np.tile(t_w2c, (n, 1)),
            }
        if viz_extrinsics is not None:
            K, _ = self._load_camera_intrinsics(paths)
            if K is not None:
                group = {}
                sequences_dict = {}
                if left_actions_refined is not None:
                    group["left"] = {
                        "ee_pts": left_actions_refined.ee_pts,
                        "ee_oris": left_actions_refined.ee_oris,
                        "ee_widths": left_actions_refined.ee_widths,
                    }
                    sequences_dict["left"] = left_sequence
                if right_actions_refined is not None:
                    group["right"] = {
                        "ee_pts": right_actions_refined.ee_pts,
                        "ee_oris": right_actions_refined.ee_oris,
                        "ee_widths": right_actions_refined.ee_widths,
                    }
                    sequences_dict["right"] = right_sequence

                # Add actual finger tip positions for precise jaw line.
                # Prefer per-frame extrinsics (moving-camera datasets like
                # vitra/egoverse) so jaw_pts share the true world frame with
                # ee_pts; fall back to static T_cam2robot for static-camera
                # datasets (arx/acone) where they're equivalent.
                for side in list(group.keys()):
                    hd_path = getattr(paths, f"hand_data_{side}", None)
                    if not (hd_path and os.path.exists(str(hd_path))):
                        continue
                    hd = np.load(str(hd_path), allow_pickle=True)
                    kpts_cf = hd['kpts_3d']  # (T, 21, 3) camera frame
                    if self.per_frame_extrinsics is not None:
                        R_c2w = self.per_frame_extrinsics['R_c2w']
                        t_c2w = self.per_frame_extrinsics['t_c2w']
                        T = min(kpts_cf.shape[0], R_c2w.shape[0])
                        kpts_rf = np.zeros((T, 21, 3), dtype=np.float64)
                        for t_i in range(T):
                            kpts_rf[t_i] = (R_c2w[t_i] @ kpts_cf[t_i].T).T + t_c2w[t_i]
                    elif hasattr(self, 'T_cam2robot'):
                        R = self.T_cam2robot[:3, :3]
                        t = self.T_cam2robot[:3, 3]
                        kpts_rf = (R @ kpts_cf.reshape(-1, 3).T).T.reshape(kpts_cf.shape) + t
                    else:
                        continue
                    group[side]["jaw_pts"] = np.stack([kpts_rf[:, 4], kpts_rf[:, 8]], axis=1)

                output_path = os.path.join(
                    str(paths.action_processor), "video_action_overlay.mp4")

                self.visualize_eef_overlay(
                    video_path=str(paths.video_rgb_imgs),
                    output_path=output_path,
                    K=K,
                    extrinsics=viz_extrinsics,
                    union_indices=union_indices,
                    data_groups=[group],
                    group_labels=["ACTION"],
                    sequences=sequences_dict,
                )
        # =======================================================

    # ====================== 异常值过滤 ======================
    @staticmethod
    def _filter_world_space_outliers(grasp_centers, ee_oris, hand_detected,
                                     velocity_mult=5.0, fps=30, max_rounds=2):
        """世界系 eef position + rotation outlier filtering。

        对 retargeting 后的 eef 位置和旋转做异常检测。
        位置：grasp center 帧间位移
        旋转：相邻帧旋转矩阵的角度差（geodesic distance）

        就地修改 hand_detected 和 grasp_centers，返回被过滤的帧数。
        """
        pos_floor = 0.9 / fps
        rot_floor = 10.0 / fps
        n_before = int(hand_detected.sum())

        for _ in range(max_rounds):
            det_idx = np.where(hand_detected)[0]
            if len(det_idx) < 3:
                break

            pts = grasp_centers[det_idx]
            pos_vels = np.linalg.norm(np.diff(pts, axis=0), axis=1)

            oris = ee_oris[det_idx]
            rot_vels = np.zeros(len(det_idx) - 1)
            for k in range(len(det_idx) - 1):
                R_diff = oris[k + 1] @ oris[k].T
                trace = np.clip(np.trace(R_diff), -1.0, 3.0)
                rot_vels[k] = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))

            if len(pos_vels) == 0:
                break

            pos_pos = pos_vels[pos_vels > 0]
            med_pos = float(np.median(pos_pos)) if pos_pos.size >= 3 else 0.0
            pos_thresh = max(med_pos * velocity_mult, pos_floor)
            pos_jumped = pos_vels > pos_thresh

            rot_pos = rot_vels[rot_vels > 0]
            med_rot = float(np.median(rot_pos)) if rot_pos.size >= 3 else 0.0
            rot_thresh = max(med_rot * velocity_mult, rot_floor)
            rot_jumped = rot_vels > rot_thresh

            jumped = pos_jumped | rot_jumped
            if not jumped.any():
                break

            for j in np.where(jumped)[0]:
                fid = det_idx[j + 1]
                hand_detected[fid] = False
                grasp_centers[fid] = 0.0

        n_filtered = n_before - int(hand_detected.sum())
        if n_filtered > 0:
            logger.info(f'[action] world-space outlier filter removed {n_filtered} frames')
        return n_filtered

    @staticmethod
    def _filter_eef_out_of_frame(grasp_centers, hand_detected, extrinsics,
                                  K, img_w, img_h, oob_margin_px=50):
        """标记 eef 深度为负或投影超出边界 oob_margin_px 像素的帧为 invalid（per-hand）。

        - depth ≤ 0：EEF 在相机后方 (oob_depth_neg) → invalid
        - projected pixel > oob_margin_px outside frame (oob_dist_px) → invalid

        就地修改 hand_detected，返回被过滤的帧数。
        """
        n_before = int(hand_detected.sum())
        R_w2c = extrinsics['R_w2c']
        t_w2c = extrinsics['t_w2c']
        T = len(grasp_centers)

        for t in range(T):
            if not hand_detected[t]:
                continue
            pt_cam = R_w2c[t] @ grasp_centers[t] + t_w2c[t]
            if pt_cam[2] <= 0:
                hand_detected[t] = False
                continue
            px = K @ pt_cam
            u, v = px[0] / px[2], px[1] / px[2]
            if u < -oob_margin_px or u >= img_w + oob_margin_px or \
               v < -oob_margin_px or v >= img_h + oob_margin_px:
                hand_detected[t] = False

        n_filtered = n_before - int(hand_detected.sum())
        if n_filtered > 0:
            logger.info(f'[action] eef oob filter removed {n_filtered} frames (depth_neg or >{oob_margin_px}px outside frame)')
        return n_filtered
    # ==========================================================

    # ====================== 逐帧外参处理方法 ======================
    def _process_hand_sequence_with_extrinsics(
        self,
        sequence: HandSequence,
        extrinsics: dict,
        is_left: bool = False,
    ) -> Tuple[EEActions, np.ndarray]:
        """
        使用逐帧外参将相机系关节点转到固定世界系，
        直接从原始 MANO 关节点提取夹爪位姿（不经过 HandModel 约束拟合）。

        Returns:
            EEActions: 夹爪位姿
            hand_det: (T,) bool, 经过世界系 outlier filter 后的 valid mask
        """
        kpts_3d_cam = sequence.kpts_3d  # (T, 21, 3) camera frame
        T_total = kpts_3d_cam.shape[0]

        R_c2w = extrinsics['R_c2w']  # (T_ext, 3, 3)
        t_c2w = extrinsics['t_c2w']  # (T_ext, 3)

        T = min(T_total, R_c2w.shape[0])

        # Step 1: 逐帧变换到世界系
        kpts_3d_world = np.zeros((T, 21, 3), dtype=np.float64)
        for t in range(T):
            kpts_3d_world[t] = (R_c2w[t] @ kpts_3d_cam[t].T).T + t_c2w[t]

        hand_det = sequence.hand_detected[:T].copy()

        # Step 2: 直接从原始 MANO 世界系关节点提取 grasp metrics
        grasp_centers, z_axes, ee_widths, forward_raw = self._extract_human_grasp_metrics(
            kpts_3d_world, is_left, self.grasp_finger_mode
        )

        # Step 3: 构建正交机械臂末端坐标系
        ee_oris = self._build_universal_gripper_frame(
            grasp_centers, z_axes, forward_raw, hand_det,
            human_widths=ee_widths,
        )

        # Step 4: 世界系异常值过滤
        self._filter_world_space_outliers(grasp_centers, ee_oris, hand_det, fps=self.fps)

        # Step 5: 超出画面过滤
        if self._K is not None and self._img_w > 0:
            self._filter_eef_out_of_frame(
                grasp_centers, hand_det, extrinsics,
                self._K, self._img_w, self._img_h)

        return EEActions(
            ee_pts=grasp_centers,
            ee_oris=ee_oris,
            ee_widths=ee_widths
        ), hand_det

    def _load_sequences(self, paths) -> Tuple[HandSequence, HandSequence]:
        """
        Load hand sequences from disk for both left and right hands.

        HandSequence objects contain the processed keypoint data, detection flags,
        and other metadata needed for action processing.

        Args:
            paths: Paths object containing file locations for hand data

        Returns:
            Tuple[HandSequence, HandSequence]: Left and right hand sequences
        """
        return (
            HandSequence.load(paths.hand_data_left),
            HandSequence.load(paths.hand_data_right)
        )

    def _process_hand_sequence(
        self,
        sequence: HandSequence,
        T_cam2robot: np.ndarray,
        is_left: bool = True,
    ) -> EEActions:
        """
        Process a single hand sequence into end-effector actions.

        Uses MANO keypoints (thumb tip 4, index tip 8).
        Orientation convention: X=forward, Y=down, Z=left.
        """
        kpts_3d_cf = sequence.kpts_3d
        kpts_3d_rf = ActionProcessor._convert_pts_to_robot_frame(kpts_3d_cf, T_cam2robot)

        thumb_tip = kpts_3d_rf[:, 4]
        index_tip = kpts_3d_rf[:, 8]
        index_dip = kpts_3d_rf[:, 7]
        index_ref = index_tip * (2.0/3.0) + index_dip * (1.0/3.0)
        wrist = kpts_3d_rf[:, 0]

        ee_pts = (thumb_tip + index_tip) / 2
        ee_widths = np.linalg.norm(thumb_tip - index_tip, axis=1)

        if self.grasp_finger_mode == "index_only":
            z_ref = index_tip
        else:
            z_ref = index_ref
        if is_left:
            z_axes_raw = z_ref - thumb_tip
        else:
            z_axes_raw = thumb_tip - z_ref
        human_widths = np.linalg.norm(z_axes_raw, axis=1)
        z_axes = z_axes_raw / (human_widths[:, np.newaxis] + 1e-8)
        if self.grasp_finger_mode == "index_only":
            thumb_dip = kpts_3d_rf[:, 3]
            forward_raw = thumb_tip - thumb_dip
        else:
            forward_raw = index_tip - wrist

        ee_oris = ActionProcessor._build_universal_gripper_frame(
            ee_pts, z_axes, forward_raw, sequence.hand_detected, human_widths)

        return EEActions(
            ee_pts=ee_pts,
            ee_oris=ee_oris,
            ee_widths=ee_widths,
        )

    def _refine_actions(
        self,
        sequence: HandSequence,
        actions: EEActions,
        union_indices: np.ndarray,
        hand_side: str,
        hand_valid_world: Optional[np.ndarray] = None,
    ) -> EEActions:
        """
        Refine actions to handle missing hand detections using last-valid-value interpolation.

        Args:
            sequence (HandSequence): Original hand sequence with detection flags
            actions (EEActions): Raw actions from hand model
            union_indices (np.ndarray): Frame indices to include in final trajectory
            hand_side (str): "left" or "right" for neutral pose generation
            hand_valid_world (Optional[np.ndarray]): Filtered validity mask from world-space
                outlier filter + out-of-frame filter. If provided, used instead of
                sequence.hand_detected for carry-forward decisions.

        Returns:
            EEActions: Refined actions with interpolated values for missing detections
        """
        valid_mask = hand_valid_world if hand_valid_world is not None else sequence.hand_detected

        # Find frames where this hand was actually detected
        hand_detected_indices = np.where(valid_mask)[0]

        # If no valid detections, return neutral pose for entire sequence
        if len(hand_detected_indices) == 0:
            return self._get_neutral_actions(hand_side, len(union_indices))

        # Apply carry-forward interpolation
        return self._apply_carry_forward_interpolation(valid_mask, actions, union_indices, hand_detected_indices)

    def _apply_carry_forward_interpolation(
        self,
        valid_mask: np.ndarray,
        actions: EEActions,
        union_indices: np.ndarray,
        hand_detected_indices: np.ndarray
    ) -> EEActions:
        """Apply last-valid-value interpolation to fill missing detections."""
        # Initialize with first valid detection values
        first_valid_idx = hand_detected_indices[0]
        last_valid_pt = actions.ee_pts[first_valid_idx]
        last_valid_ori = actions.ee_oris[first_valid_idx]
        last_valid_width = actions.ee_widths[first_valid_idx]

        # Process each frame in the union sequence
        ee_pts_refined = []
        ee_oris_refined = []
        ee_widths_refined = []

        for idx in union_indices:
            if valid_mask[idx]:
                # Update with new valid values when available
                last_valid_pt = actions.ee_pts[idx]
                last_valid_ori = actions.ee_oris[idx]
                last_valid_width = actions.ee_widths[idx]

            # Always append the last valid values (carry-forward for missing frames)
            ee_pts_refined.append(last_valid_pt)
            ee_oris_refined.append(last_valid_ori)
            ee_widths_refined.append(last_valid_width)

        return EEActions(
            ee_pts=np.array(ee_pts_refined),
            ee_oris=np.array(ee_oris_refined),
            ee_widths=np.array(ee_widths_refined),
        )

    def _get_neutral_actions(self, hand_side: str, n_frames: int) -> EEActions:
        """
        Generate neutral pose actions when no hand detection is available.

        Neutral poses place the robot arms in out-of-frame positions.

        Args:
            hand_side (str): "left" or "right" to determine which neutral pose to use
            n_frames (int): Number of frames to generate

        Returns:
            EEActions: Neutral pose actions for the specified number of frames
        """
        # Define neutral pose configurations
        neutral_configs = {
            "single_arm": {
                "right": {"pos": [0.2, -0.8, 0.3], "quat": [1, 0.0, 0.0, 0.0]},
                "left": {"pos": [0.2, 0.8, 0.3], "quat": [1, 0.0, 0.0, 0.0]}
            },
            "shoulders": {
                "right": {"pos": [0.4, -0.5, 0.3], "quat": [-0.7071, 0.0, 0.0, 0.7071]},
                "left": {"pos": [0.4, 0.5, 0.3], "quat": [0.7071, 0.0, 0.0, 0.7071]}
            }
        }

        # Get configuration for current setup and hand
        config = neutral_configs[self.bimanual_setup][hand_side]

        # Convert to numpy arrays and create rotation matrix
        neutral_pos = np.array(config["pos"])
        neutral_ori = Rotation.from_quat(config["quat"], scalar_first=False).as_matrix()
        neutral_width = 0.085  # Standard gripper opening (8.5cm)
        # neutral_width = 0.065

        # Create arrays replicated for all frames
        return EEActions(
            ee_pts=np.repeat(neutral_pos.reshape(1, 3), n_frames, axis=0),
            ee_oris=np.repeat(neutral_ori.reshape(1, 3, 3), n_frames, axis=0),
            ee_widths=np.full(n_frames, neutral_width)
        )

    def _save_results(
        self,
        paths: Paths,
        union_indices: np.ndarray,
        left_actions: Optional[EEActions] = None,
        right_actions: Optional[EEActions] = None,
        hand_valid_world_left: Optional[np.ndarray] = None,
        hand_valid_world_right: Optional[np.ndarray] = None,
    ) -> None:
        """
        Save processed action results to disk in NPZ format.

        Args:
            paths (Paths): File path configuration object
            union_indices (np.ndarray): Frame indices (np.arange(T), all frames preserved)
            left_actions (Optional[EEActions]): Left hand actions to save
            right_actions (Optional[EEActions]): Right hand actions to save
            hand_valid_world_left (Optional[np.ndarray]): World-space outlier filter result for left hand
            hand_valid_world_right (Optional[np.ndarray]): World-space outlier filter result for right hand
        """
        # Create output directory if it doesn't exist
        os.makedirs(paths.action_processor, exist_ok=True)

        # Save actions for each hand if provided
        if left_actions is not None:
            self._save_hand_actions(paths.actions_left, union_indices, left_actions, hand_valid_world_left)
        if right_actions is not None:
            self._save_hand_actions(paths.actions_right, union_indices, right_actions, hand_valid_world_right)

    def _save_hand_actions(self, base_path: str, union_indices: np.ndarray, actions: EEActions,
                           hand_valid_world: Optional[np.ndarray] = None) -> None:
        """Save actions for a single hand to NPZ file."""
        file_path = str(base_path).split(".npz")[0] + f"_{self.bimanual_setup}.npz"
        save_dict = dict(
            union_indices=union_indices,
            ee_pts=actions.ee_pts,
            ee_oris=actions.ee_oris,
            ee_widths=actions.ee_widths,
        )
        if hand_valid_world is not None:
            save_dict['hand_valid_world'] = hand_valid_world
        np.savez(file_path, **save_dict)

    @staticmethod
    def _convert_pts_to_robot_frame(skeleton_poses_cf: np.ndarray, T_cam2robot: np.ndarray) -> np.ndarray:
        """
        Convert hand keypoints from camera frame to robot frame coordinates.

        Args:
            skeleton_poses_cf (np.ndarray): Hand poses in camera frame, shape (N, 21, 3)
            T_cam2robot (np.ndarray): 4x4 transformation matrix from camera to robot frame

        Returns:
            np.ndarray: Hand poses in robot frame, shape (N, 21, 3)
        """
        # Convert to homogeneous coordinates by adding ones
        pts_h = np.ones((skeleton_poses_cf.shape[0], skeleton_poses_cf.shape[1], 1))
        skeleton_poses_cf_h = np.concatenate([skeleton_poses_cf, pts_h], axis=-1)

        # Apply transformation matrix to convert coordinate frames
        skeleton_poses_rf_h0 = np.einsum('ij,bpj->bpi', T_cam2robot, skeleton_poses_cf_h)

        # Remove homogeneous coordinate and return 3D points
        return skeleton_poses_rf_h0[..., :3]
