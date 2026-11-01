"""
Robot Inpainting Processor Module

This module uses MuJoCo to render robot models and overlay them onto human demonstration videos.

Processing Pipeline:
1. Load smoothed robot trajectories from previous processing stages
2. Initialize MuJoCo robot simulation with calibrated camera parameters
3. For each frame:
   - Move simulated robot to target pose from human demonstration
   - Render robot from calibrated camera viewpoint
   - Apply depth-based occlusion handling (Optional)
   - Create robot overlay on human demonstration video
4. Generate training data with robot state annotations
5. Save robot-inpainted videos and training data
"""

import os

# Ensure MuJoCo GL backend is set before import (critical for joblib workers)
os.environ.setdefault("MUJOCO_GL", os.environ.get("PYOPENGL_PLATFORM", "osmesa"))
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import numpy as np
import cv2
import mediapy as media
from scipy.spatial.transform import Rotation, Slerp
import mujoco

from typing import Tuple, Dict, List, Optional, Any
import logging
from dataclasses import dataclass

from ego2robot.processors.ego2robot_data import TrainingData, TrainingDataSequence
from ego2robot.processors.base_processor import BaseProcessor
from ego2robot.processors.robot_inpaint.mujoco_twin_robot import MujocoTwinRobot, MujocoCameraParams, GRIPPER_PHYSICAL_LIMITS as MUJOCO_GRIPPER_LIMITS, GRIPPER_INPUT_RANGE
from ego2robot.processors.robot_inpaint.mujoco_bimanual import MujocoTwinBimanualRobot
from ego2robot.processors.paths import Paths

import hashlib

logger = logging.getLogger(__name__)

@dataclass
class RobotState:
    """
    Container for robot state data including pose and gripper configuration.
    
    Attributes:
        pos: 3D position coordinates in world frame
        ori_xyzw: Quaternion orientation in XYZW format (scalar-last)
        gripper_pos: Gripper opening distance or action value
    """
    pos: np.ndarray
    ori_xyzw: np.ndarray
    gripper_pos: float

class RobotInpaintProcessor(BaseProcessor):  
    """
    Uses mujoco to overlay robot on human inpainted images.
    """
    # Processing constants for quality control and output formatting
    TRACKING_ERROR_THRESHOLD = 0.05  # Maximum tracking error in meters
    BIMANUAL_OVERLAP_THRESHOLD = 1    # Max allowed cross-robot contact count
    ROBOT_COVERAGE_THRESHOLD = 0.70   # Max allowed robot mask / image area ratio

    # Non-interactive zone: region where an open gripper is idle rather than manipulating.
    NI_ZONE_LEFT_MIN = np.array([0.0495, -0.2046, -0.2461])
    NI_ZONE_LEFT_MAX = np.array([0.3090, -0.0076, 0.0469])
    NI_ZONE_RIGHT_MIN = np.array([0.0453, -0.4910, -0.2088])
    NI_ZONE_RIGHT_MAX = np.array([0.3260, -0.3026, 0.0257])
    NI_GRIPPER_WIDTH_THRESHOLD = 0.045  # 45mm — gripper must be open (not grasping) to be NI
    NI_ORI_WEIGHT = 0.1  # orientation error weight in NI zone when grasping
    NI_ORI_WEIGHT_OPEN = 0.02  # orientation error weight in NI zone when gripper open (idle)

    def _is_ni(self, pos, gripper_width, side):
        """Check if a hand is in the non-interactive zone with open gripper (for IK cost)."""
        if pos is None:
            return False
        if side == "left":
            zone_min, zone_max = self.NI_ZONE_LEFT_MIN, self.NI_ZONE_LEFT_MAX
            has = self._has_left
        else:
            zone_min, zone_max = self.NI_ZONE_RIGHT_MIN, self.NI_ZONE_RIGHT_MAX
            has = self._has_right
        in_zone = has and np.all(pos >= zone_min) and np.all(pos <= zone_max)
        gripper_open = gripper_width >= self.NI_GRIPPER_WIDTH_THRESHOLD
        return in_zone and gripper_open

    def _in_ni_zone(self, pos, side):
        """Check if position is in NI zone (for valid judgment, ignores gripper)."""
        if pos is None:
            return False
        if side == "left":
            return self._has_left and np.all(pos >= self.NI_ZONE_LEFT_MIN) and np.all(pos <= self.NI_ZONE_LEFT_MAX)
        else:
            return self._has_right and np.all(pos >= self.NI_ZONE_RIGHT_MIN) and np.all(pos <= self.NI_ZONE_RIGHT_MAX)
    DEFAULT_FPS = 15                 # Standard frame rate for output videos
    DEFAULT_CODEC = "h264"          # Lossless codec for high-quality output

    def __init__(self, args: Any) -> None:
        """
        Initialize the robot inpainting processor with simulation parameters.
        
        Args:
            args: Command line arguments containing robot configuration,
                 camera parameters, and processing options
        """
        super().__init__(args)
        self.use_depth = self.depth_for_overlay

        # Gripper limits are now looked up from MUJOCO_GRIPPER_LIMITS[self.robot]
        # (imported from ego2robot.processors.robot_inpaint.mujoco_twin_robot) at runtime in _compute_gripper_actions.

    def _initialize_robot(self, right_base_pos=None, left_base_pos=None,
                          right_base_quat=None, left_base_quat=None,
                          n_steps_short=10, n_steps_long=75) -> None:
        """
        Initialize the twin robot simulation with calibrated camera parameters.
        Uses pure MuJoCo + mink (no robosuite).
        """
        # Generate MuJoCo camera parameters from real-world calibration
        camera_params = self._get_mujoco_camera_params()
        img_w, img_h = self._get_image_dimensions()

        print(f"[RobotInpaint] _initialize_robot: {self.robot} ({self.bimanual_setup})")
        print(f"  Camera: pos={camera_params.pos}, fov={camera_params.fov:.1f}°")
        print(f"  Intrinsics: fx={camera_params.focalpixel[0]:.1f} fy={camera_params.focalpixel[1]:.1f} "
              f"pp=({camera_params.principalpixel[0]:.1f}, {camera_params.principalpixel[1]:.1f})")
        print(f"  Resolution: {img_w}x{img_h}")

        # Initialize appropriate robot configuration
        if self.bimanual_setup == "single_arm":
            self.twin_robot = MujocoTwinRobot(
                self.robot,
                camera_params,
                camera_height=img_h,
                camera_width=img_w,
                n_steps_short=3,
                n_steps_long=75,
                debug_cameras=self.debug_cameras,
                square=self.square,
                minimal_gripper_mask=self.cfg.get("minimal_gripper_mask", False),
            )
        elif self.robot == "ACone":
            from ego2robot.processors.robot_inpaint.mujoco_acone import MujocoTwinACone
            self.twin_robot = MujocoTwinACone(
                camera_params,
                camera_height=img_h,
                camera_width=img_w,
                n_steps_short=n_steps_short,
                n_steps_long=n_steps_long,
                debug_cameras=self.debug_cameras,
                square=self.square,
                minimal_gripper_mask=self.cfg.get("minimal_gripper_mask", False),
                enable_cross_collision=self.cfg.get("enable_cross_collision", False),
                calibration=self.calibration,
            )
        else:
            self.twin_robot = MujocoTwinBimanualRobot(
                self.robot,
                camera_params,
                camera_height=img_h,
                camera_width=img_w,
                n_steps_short=n_steps_short,
                n_steps_long=n_steps_long,
                debug_cameras=self.debug_cameras,
                square=self.square,
                robot0_base_pos=right_base_pos,
                robot1_base_pos=left_base_pos,
                robot0_base_quat=right_base_quat,
                robot1_base_quat=left_base_quat,
                use_raw_orientation=(self.per_frame_extrinsics is not None),
                minimal_gripper_mask=self.cfg.get("minimal_gripper_mask", False),
                enable_cross_collision=self.cfg.get("enable_cross_collision", False),
            )

    def _move_robot_bases(self, right_base_pos, left_base_pos,
                          right_base_quat=None, left_base_quat=None):
        """Move robot bases directly via MuJoCo model (no robosuite sim wrapper)."""
        model = self.twin_robot.model
        data = self.twin_robot.data

        items = [
            (0, right_base_pos, right_base_quat, "Right"),
            (1, left_base_pos, left_base_quat, "Left"),
        ]

        for robot_idx, target_pos, target_quat, side in items:
            if target_pos is None:
                continue

            base_body_name = None
            # IMPORTANT: prefer mount first — it is a direct child of worldbody,
            # so body_pos is in world coordinates.  robot{i}_base is a CHILD of
            # mount, so its body_pos would be relative to mount (wrong).
            for candidate in [f"robot{robot_idx}_mount", f"robot{robot_idx}_base",
                              f"robot{robot_idx}_link0"]:
                try:
                    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, candidate)
                    if bid >= 0:
                        base_body_name = candidate
                        break
                except Exception:
                    continue

            if base_body_name is None:
                # Fixed-base scenes (e.g. ACone) have a single shared base_link
                # and no per-arm mount body, so there is nothing to move.
                continue

            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body_name)
            model.body_pos[body_id] = target_pos
            if target_quat is not None:
                model.body_quat[body_id] = target_quat

        mujoco.mj_forward(model, data)

    def __del__(self):
        """Clean up robot simulation resources."""
        if hasattr(self, 'twin_robot'):
            try:
                self.twin_robot.close()
            except Exception:
                pass

    def process_one_demo(self, data_sub_folder: str) -> None:
        """
        Process a single demonstration to create robot-inpainted visualization.

        If cfg.all_robots is True, iterates over every robot in robot_pool
        for this demo. Otherwise picks one robot deterministically.

        Args:
            data_sub_folder: Path to demonstration data folder containing
                           smoothed trajectories and original video data
        """
        all_robots_mode = self.cfg.get("all_robots", False)
        robot_pool = list(self.cfg.get("robot_pool", [self.robot]))

        if all_robots_mode:
            robots_to_run = robot_pool
        else:
            # Deterministic random robot selection per (dataset, demo)
            demo_name = self.cfg.get("demo_name", "")
            seed = int(hashlib.md5(f"{demo_name}_{data_sub_folder}".encode()).hexdigest(), 16) % (2**32)
            rng = np.random.RandomState(seed)
            robots_to_run = [rng.choice(robot_pool)]

        # Pre-load demo-level data/images once when processing multiple robots.
        # video_human_inpaint and masks_arm are robot-agnostic; loading them 15x
        # per demo causes redundant network IO on distributed filesystems.
        _shared_data = None
        _shared_images = None
        if len(robots_to_run) > 1:
            try:
                _pre_save_folder = self.get_save_folder(data_sub_folder)
                _pre_paths = self.get_paths(_pre_save_folder)
                _shared_data = self._load_data(_pre_paths)
                _shared_images = self._load_images(_pre_paths, _shared_data["union_indices"])
            except Exception as e:
                print(f"[RobotInpaint] WARNING: could not pre-load shared data, falling back to per-robot load: {e}")
                _shared_data = None
                _shared_images = None

        for robot in robots_to_run:
            try:
                # Deterministic seed per (dataset, demo, robot) for reproducible domain randomization
                demo_name = self.cfg.get("demo_name", "")
                style_seed = int(hashlib.md5(f"{demo_name}_{data_sub_folder}_{robot}".encode()).hexdigest(), 16) % (2**32)
                style_rng = np.random.RandomState(style_seed)
                self._style_alpha_L = style_rng.uniform(0.0, 0.4)
                self._style_alpha_ab = style_rng.uniform(0.0, 0.25)
                self._style_rng = style_rng  # saved for color randomization
                self._process_one_demo_with_robot(data_sub_folder, robot,
                                                   _shared_data=_shared_data,
                                                   _shared_images=_shared_images)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"[RobotInpaint] ERROR processing demo={data_sub_folder} robot={robot}: {e}")
                raise

    def _process_one_demo_with_robot(self, data_sub_folder: str, robot: str,
                                      _shared_data=None, _shared_images=None) -> None:
        """Process a single (demo, robot) pair."""
        self.robot = robot

        # Color suffix for output filenames
        color_mode = self.cfg.get("randomize_robot_colors", "none")
        if color_mode and color_mode != "none" and color_mode is not False:
            self._color_suffix = f"_color{color_mode}"
        else:
            self._color_suffix = ""

        print(f"[RobotInpaint] demo={data_sub_folder} | robot={self.robot} | setup={self.bimanual_setup}")

        save_folder = self.get_save_folder(data_sub_folder)
        if self._should_skip_processing(save_folder):
            return
        paths = self.get_paths(save_folder)

        self.paths = paths

        # ------ add task specific intrinsics -------
        self.current_fps = None
        if os.path.exists(paths.cam_intrinsics):
            _gt_intrinsics = None
            if self.cfg.get("known_intrinsics", False) and self.intrinsics_dict:
                _gt_intrinsics = {k: self.intrinsics_dict[k]
                                  for k in ("fx", "fy", "cx", "cy", "v_fov")
                                  if k in self.intrinsics_dict}

            self.intrinsics_matrix, self.intrinsics_dict = self._load_camera_intrinsics(paths)
            self.current_fps = self.intrinsics_dict["fps"]

            if _gt_intrinsics:
                self.intrinsics_dict.update(_gt_intrinsics)
                fx, fy = _gt_intrinsics["fx"], _gt_intrinsics["fy"]
                cx, cy = _gt_intrinsics["cx"], _gt_intrinsics["cy"]
                self.intrinsics_matrix = np.array([
                    [fx, 0, cx], [0, fy, cy], [0, 0, 1]
                ], dtype=np.float64)
                logger.info(
                    "known_intrinsics=True, overriding estimated intrinsics with ground truth: "
                    "fx=%.1f, fy=%.1f, v_fov=%.4f rad", fx, fy, _gt_intrinsics["v_fov"]
                )

        # Verify inpainted video resolution matches intrinsics — mismatch is a bug in hand_inpaint
        if os.path.exists(paths.video_human_inpaint):
            cap = cv2.VideoCapture(paths.video_human_inpaint)
            if cap.isOpened():
                inpaint_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                inpaint_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
                left_info = self.intrinsics_dict.get("left", self.intrinsics_dict)
                intr_w = left_info.get("new_w", inpaint_w)
                intr_h = left_info.get("new_h", inpaint_h)
                if inpaint_w != intr_w or inpaint_h != intr_h:
                    raise ValueError(
                        f"[RobotInpaint] Inpainted video resolution ({inpaint_w}x{inpaint_h}) "
                        f"does not match intrinsics ({intr_w}x{intr_h}). "
                        f"This is a bug in hand_inpaint — fix it there, not here."
                    )

        # ================== Per-frame camera extrinsics =====================
        self.per_frame_extrinsics = self._load_per_frame_extrinsics(paths)
        # ============================================================

        # ================================================================
        data = _shared_data if _shared_data is not None else self._load_data(paths)
        self.union_indices = data["union_indices"]

        right_base_pos, left_base_pos, right_base_quat, left_base_quat, base_search_err, base_search_time, has_right, has_left = \
            self._compute_robot_base_positions(data)
        self._base_search_err = base_search_err
        self._base_search_time = base_search_time
        self._has_right = has_right
        self._has_left = has_left
        
        # Reinitialize robot simulation for each demo to ensure clean state
        self.__del__()
        self._initialize_robot(right_base_pos, left_base_pos,
                               right_base_quat, left_base_quat,
                               n_steps_short=10, n_steps_long=75)

        # Optionally randomize robot colors per body (domain randomization)
        color_mode = self.cfg.get("randomize_robot_colors", "none")
        if color_mode and color_mode != "none" and color_mode is not False:
            self._randomize_geom_colors(self._style_rng, mode=str(color_mode))

        self._visualize_all_coordinate_systems(
            os.path.join(save_folder, f"debug_stage0_{self.robot}.png"),
            data=data, stage="Stage 0: Raw data in WORLD frame"
        )
        self.visualize_camera_consistency(paths, data, save_folder)

        # ============================================================
        # Run IK warmup before visualization so the robot reaches the frame-0 target pose
        # ============================================================
        gripper_actions, gripper_widths = self._process_gripper_widths(paths, data)
        
        first_left = self._get_robot_state(
            data['ee_pts_left'][0], data['ee_oris_left'][0], gripper_widths['left'][0], is_left=True,
        )
        first_right = self._get_robot_state(
            data['ee_pts_right'][0], data['ee_oris_right'][0], gripper_widths['right'][0], is_left=False,
        )
        if self.bimanual_setup == "single_arm":
            if self.target_hand == "left":
                warmup_state = {
                    "pos": first_left.pos,
                    "ori_xyzw": first_left.ori_xyzw,
                    "gripper_pos": first_left.gripper_pos,
                }
            else:
                warmup_state = {
                    "pos": first_right.pos,
                    "ori_xyzw": first_right.ori_xyzw,
                    "gripper_pos": first_right.gripper_pos,
                }
        else:
            # Override absent arm's target to current position (same as per-frame logic)
            wr_pos = first_right.pos
            wr_ori = first_right.ori_xyzw
            wr_grip = first_right.gripper_pos
            wl_pos = first_left.pos
            wl_ori = first_left.ori_xyzw
            wl_grip = first_left.gripper_pos
            if not self._has_right:
                _cur_pos = self.twin_robot.data.site_xpos[self.twin_robot._eef_site_0].copy()
                _cur_ori = self.twin_robot.data.site_xmat[self.twin_robot._eef_site_0].reshape(3, 3).copy()
                _rs = self._get_robot_state(_cur_pos, _cur_ori, 0.08, is_left=False)
                wr_pos, wr_ori, wr_grip = _rs.pos, _rs.ori_xyzw, _rs.gripper_pos
            if not self._has_left:
                _cur_pos = self.twin_robot.data.site_xpos[self.twin_robot._eef_site_1].copy()
                _cur_ori = self.twin_robot.data.site_xmat[self.twin_robot._eef_site_1].reshape(3, 3).copy()
                _ls = self._get_robot_state(_cur_pos, _cur_ori, 0.08, is_left=True)
                wl_pos, wl_ori, wl_grip = _ls.pos, _ls.ori_xyzw, _ls.gripper_pos
            warmup_state = {
                "pos": [wr_pos, wl_pos],
                "ori_xyzw": [wr_ori, wl_ori],
                "gripper_pos": [wr_grip, wl_grip],
            }

        print(f"\n  [Warmup] warmup_state pos: R={warmup_state['pos'][0]}, L={warmup_state['pos'][1]}")
        print("  [Warmup] Starting IK warmup for frame 0...")

        # Home position padding: multi-step transition from home to first target.
        # Instead of jumping directly to the target, gradually interpolate from
        # the home EEF position to the first frame target over N steps.
        # This gives the IK solver a smooth ramp and avoids local optima.
        N_WARMUP_STEPS = 20
        self.twin_robot.reset()
        offset = getattr(self.twin_robot, '_LEFT_ARMBASE_OFFSET', np.zeros(3))

        home_pos_r = self.twin_robot.data.site_xpos[self.twin_robot._eef_site_0].copy() - offset
        home_pos_l = self.twin_robot.data.site_xpos[self.twin_robot._eef_site_1].copy() - offset

        target_pos_r = np.asarray(warmup_state['pos'][0])
        target_pos_l = np.asarray(warmup_state['pos'][1])

        print(f"  [Warmup] Home pos: R={home_pos_r}, L={home_pos_l}")
        print(f"  [Warmup] Running {N_WARMUP_STEPS}-step home->target transition...")

        for step in range(N_WARMUP_STEPS):
            alpha = (step + 1) / N_WARMUP_STEPS
            interp_state = {
                "pos": [
                    (1 - alpha) * home_pos_r + alpha * target_pos_r,
                    (1 - alpha) * home_pos_l + alpha * target_pos_l,
                ],
                "ori_xyzw": warmup_state['ori_xyzw'],
                "gripper_pos": warmup_state['gripper_pos'],
            }
            self.twin_robot.move_to_target_state(
                interp_state, init=(step == 0), render=False)

        self._visualize_all_coordinate_systems(
            os.path.join(save_folder, f"debug_stage1_{self.robot}.png"),
            data=data, stage="Stage 1: Raw data in WORLD frame"
        )
        self.visualize_camera_consistency(paths, data, save_folder)

        images = _shared_images if _shared_images is not None else self._load_images(paths, data["union_indices"])

        # Process all frames to generate robot overlays and training data
        sequence, img_overlay, img_overlay_axes, img_birdview, img_sim_pure, img_topview, img_mask_vis, all_masks, execution_logs = self._process_frames(
            images, data, gripper_actions, gripper_widths, paths
        )
        
        # Save comprehensive results
        self._save_results(paths, sequence, img_overlay, img_overlay_axes, img_birdview, img_sim_pure, img_topview, img_mask_vis, all_masks, execution_logs, data=data)

    def _get_lookat_rotation(self, cam_pos, target_pos, up_hint=None):
        """Compute the LookAt rotation matrix R_c2w (MuJoCo: -Z optical axis, +X right, -Y up)."""
        if up_hint is None:
            up_hint = np.array([0.0, 0.0, 1.0])

        forward_w = target_pos - cam_pos
        forward_w /= np.linalg.norm(forward_w)

        right_w = np.cross(forward_w, up_hint)
        if np.linalg.norm(right_w) < 1e-6:
            right_w = np.array([1.0, 0.0, 0.0])
        else:
            right_w /= np.linalg.norm(right_w)

        true_up_w = np.cross(right_w, forward_w)
        R_c2w = np.column_stack([right_w, true_up_w, -forward_w])
        return R_c2w

    def _get_mujoco_camera_params_at_frame(self, frame_idx: int) -> MujocoCameraParams:
        """
        Use the real camera extrinsics directly, without any extra transform.
        Data and camera live in the same world frame.
        """
        R_c2w_i = self.per_frame_extrinsics['R_c2w'][frame_idx]
        t_c2w_i = self.per_frame_extrinsics['t_c2w'][frame_idx]

        # Camera position is simply t_c2w
        cam_pos = t_c2w_i

        # Camera orientation: convert the real camera R_c2w into a MuJoCo quaternion
        camera_ori_wxyz = self._convert_real_camera_ori_to_mujoco(R_c2w_i.copy())

        img_w, img_h = self._get_image_dimensions()
        offset = self._calculate_image_offset(img_w, img_h)
        fx, fy, cx, cy = self._get_camera_intrinsics(offset)
        sensor_width, sensor_height = self._calculate_sensor_size(img_w, img_h, fx, fy)
        camera_name = "zed" #if self.epic else "frontview"

        v_fov = self.intrinsics_dict.get("v_fov", 0.0)
        if v_fov == 0.0:
            v_fov = float(2 * np.degrees(np.arctan(img_h / (2 * fy))))

        return MujocoCameraParams(
            name=camera_name,
            pos=cam_pos,
            ori_wxyz=camera_ori_wxyz,
            fov=v_fov,
            resolution=(img_h, img_w),
            sensorsize=np.array([sensor_width, sensor_height]),
            principalpixel=np.array([img_w / 2 - cx, cy - img_h / 2]),
            focalpixel=np.array([fx, fy])
        )
    # ============================================================

    def _process_frames(self, images: Dict[str, np.ndarray], data: Dict[str, np.ndarray],
                       gripper_actions: Dict[str, np.ndarray], gripper_widths: Dict[str, np.ndarray],
                       paths: Paths) -> Tuple[TrainingDataSequence, List[np.ndarray], Optional[List[np.ndarray]]]:
        """
        Process each frame to generate robot overlays and training data.
        
        Args:
            images: Dictionary containing human demonstration images and masks
            data: Robot trajectory data (positions and orientations)
            gripper_actions: Processed gripper action commands
            gripper_widths: Gripper opening distances
            
        Returns:
            Tuple containing:
                - TrainingDataSequence with robot state annotations
                - List of robot overlay images
                - Optional list of bird's eye view images (if debug cameras enabled)
        """
        sequence = TrainingDataSequence()

        img_overlay = []
        img_overlay_axes = []  # built post-loop after stabilization
        execution_logs = []    # Execution log

        img_birdview = None
        if "birdview" in self.debug_cameras:
            img_birdview = []
            
            out_dir_birdview = os.path.join(paths.inpaint_processor, f"frames_birdview_{self.robot}_{self.bimanual_setup}")
            os.makedirs(out_dir_birdview, exist_ok=True)

        # ============================================================
        img_sim_pure = []
        img_topview = []
        img_mask_vis = []
        all_masks = []  # 0=bg, 1=arm, 2=gripper
        axes_base_buf  = []   # EEF axes drawn, no text yet (text added post-loop)
        frame_info_list = []  # per-frame flags for post-loop axes text

        total_frames = len(images['human_imgs'])
        n_valid = 0
        n_invalid_tracking = 0
        n_invalid_overlap = 0
        home_gap_threshold = int(self.cfg.get("home_gap_threshold", 10))
        home_joints_left = self.cfg.get("home_joints_left", [0]*6)
        home_joints_right = self.cfg.get("home_joints_right", [0]*6)
        if hasattr(home_joints_left, '__iter__') and not isinstance(home_joints_left, np.ndarray):
            home_joints_left = list(home_joints_left)
            home_joints_right = list(home_joints_right)
        print(f"[RobotInpaint] Processing {total_frames} frames...")

        # Pre-process: fill large gaps with home position + smooth transitions
        BLEND_POS_SPEED = float(self.cfg.get("blend_pos_speed", 3.25))   # mm/frame
        BLEND_ROT_SPEED = float(self.cfg.get("blend_rot_speed", 1.08))   # °/frame
        BLEND_MIN = int(self.cfg.get("blend_min_frames", 5))
        BLEND_MAX = int(self.cfg.get("blend_max_frames", 90))
        is_blend = np.zeros(total_frames, dtype=bool)
        self._is_blend = is_blend

        def _calc_blend_frames(pos_a, pos_b, R_a, R_b, max_consec):
            pos_dist = np.linalg.norm(pos_a - pos_b) * 1000  # mm
            rot_dist = np.degrees((R_a.inv() * R_b).magnitude())
            pos_f = pos_dist / BLEND_POS_SPEED if BLEND_POS_SPEED > 0 else 0
            rot_f = rot_dist / BLEND_ROT_SPEED if BLEND_ROT_SPEED > 0 else 0
            n = int(round(0.6 * pos_f + 0.4 * rot_f))
            return max(BLEND_MIN, min(BLEND_MAX, n, max_consec))
        for side, pts_key, valid_key, home_j, joint_names in [
            ("left", "ee_pts_left", "hand_valid_left", home_joints_left,
             ["left_joint1","left_joint2","left_joint3","left_joint4","left_joint5","left_joint6"]),
            ("right", "ee_pts_right", "hand_valid_right", home_joints_right,
             ["right_joint11","right_joint12","right_joint13","right_joint14","right_joint15","right_joint16"]),
        ]:
            hv = data.get(valid_key)
            if hv is None:
                continue
            oris_key = f"ee_oris_{side}"
            oris = data.get(oris_key)
            # Compute home EEF position + orientation via FK
            m, d = self.twin_robot.model, self.twin_robot.data
            saved_qpos = d.qpos.copy()
            d.qpos[:] = 0
            for i, jn in enumerate(joint_names):
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if jid >= 0:
                    d.qpos[m.jnt_qposadr[jid]] = home_j[i]
            mujoco.mj_forward(m, d)
            site_id = self.twin_robot._eef_site_1 if side == "left" else self.twin_robot._eef_site_0
            # Position: site_xpos - traj_offset (IK adds traj_offset back)
            traj_offset = self.calibration["left_armbase_offset"] if self.calibration else np.zeros(3)
            home_pos = d.site_xpos[site_id].copy() - traj_offset
            # Orientation: inverse of _get_robot_state mapping
            site_R = d.site_xmat[site_id].reshape(3, 3).copy()
            home_ori = np.column_stack([
                site_R[:, 2],     # dataX = gripperZ
                -site_R[:, 0],    # dataY = -gripperX
                -site_R[:, 1],    # dataZ = -gripperY
            ])
            d.qpos[:] = saved_qpos
            mujoco.mj_forward(m, d)
            home_R = Rotation.from_matrix(home_ori)
            print(f"  [Home] {side} home_pos: {home_pos}")

            pts = data[pts_key]
            consec = 0
            gap_start = -1
            for t in range(total_frames + 1):
                valid = bool(hv[t]) if t < total_frames else True
                if not valid:
                    if consec == 0:
                        gap_start = t
                    consec += 1
                else:
                    if consec > home_gap_threshold:
                        for g in range(gap_start, min(t, total_frames)):
                            pts[g] = home_pos
                            if oris is not None:
                                oris[g] = home_ori
                        half_consec = consec // 2
                        # Blend start: valid→home
                        if gap_start > 0 and oris is not None:
                            anchor_pos = pts[gap_start - 1].copy()
                            anchor_R = Rotation.from_matrix(oris[gap_start - 1])
                            n_bs = _calc_blend_frames(anchor_pos, home_pos, anchor_R, home_R, half_consec)
                            is_blend[gap_start:gap_start + n_bs] = True
                            slerp = Slerp([0, 1], Rotation.concatenate([anchor_R, home_R]))
                            for b in range(n_bs):
                                alpha = (b + 1) / (n_bs + 1)
                                pts[gap_start + b] = anchor_pos * (1 - alpha) + home_pos * alpha
                                oris[gap_start + b] = slerp(alpha).as_matrix()
                        elif gap_start > 0:
                            anchor_pos = pts[gap_start - 1].copy()
                            n_bs = _calc_blend_frames(anchor_pos, home_pos, home_R, home_R, half_consec)
                            is_blend[gap_start:gap_start + n_bs] = True
                            for b in range(n_bs):
                                alpha = (b + 1) / (n_bs + 1)
                                pts[gap_start + b] = anchor_pos * (1 - alpha) + home_pos * alpha
                        # Blend end: home→valid
                        if t < total_frames and oris is not None:
                            anchor_pos = pts[t].copy()
                            anchor_R = Rotation.from_matrix(oris[t])
                            n_be = _calc_blend_frames(home_pos, anchor_pos, home_R, anchor_R, half_consec)
                            is_blend[max(gap_start, t - n_be):t] = True
                            slerp = Slerp([0, 1], Rotation.concatenate([anchor_R, home_R]))
                            for b in range(n_be):
                                bi = t - 1 - b
                                if bi >= gap_start:
                                    alpha = (b + 1) / (n_be + 1)
                                    pts[bi] = anchor_pos * (1 - alpha) + home_pos * alpha
                                    oris[bi] = slerp(alpha).as_matrix()
                        elif t < total_frames:
                            anchor_pos = pts[t].copy()
                            n_be = _calc_blend_frames(home_pos, anchor_pos, home_R, home_R, half_consec)
                            is_blend[max(gap_start, t - n_be):t] = True
                            for b in range(n_be):
                                bi = t - 1 - b
                                if bi >= gap_start:
                                    alpha = (b + 1) / (n_be + 1)
                                    pts[bi] = anchor_pos * (1 - alpha) + home_pos * alpha
                    consec = 0

            # Interpolate small gaps (≤ threshold) between valid frames
            consec = 0
            gap_start = -1
            for t in range(total_frames + 1):
                valid = bool(hv[t]) if t < total_frames else True
                if not valid:
                    if consec == 0:
                        gap_start = t
                    consec += 1
                else:
                    if 0 < consec <= home_gap_threshold and gap_start > 0 and t < total_frames:
                        start_pos = pts[gap_start - 1].copy()
                        end_pos = pts[t].copy()
                        if oris is not None:
                            start_R = Rotation.from_matrix(oris[gap_start - 1])
                            end_R = Rotation.from_matrix(oris[t])
                            slerp_interp = Slerp([0, 1], Rotation.concatenate([start_R, end_R]))
                        for g in range(consec):
                            alpha = (g + 1) / (consec + 1)
                            pts[gap_start + g] = start_pos * (1 - alpha) + end_pos * alpha
                            if oris is not None:
                                oris[gap_start + g] = slerp_interp(alpha).as_matrix()
                    consec = 0

        for idx in range(total_frames):

            hvl = data.get('hand_valid_left')
            hvr = data.get('hand_valid_right')

            raw_pos_left = data['ee_pts_left'][idx]
            raw_pos_right = data['ee_pts_right'][idx]
            raw_ori_left = data['ee_oris_left'][idx]
            raw_ori_right = data['ee_oris_right'][idx]

            # Extract robot states for current frame
            left_state = self._get_robot_state(
                data['ee_pts_left'][idx], 
                data['ee_oris_left'][idx], 
                gripper_widths['left'][idx],
                is_left=True,
            )
            right_state = self._get_robot_state(
                data['ee_pts_right'][idx], 
                data['ee_oris_right'][idx], 
                gripper_widths['right'][idx],
                is_left=False,
            )

            # Process individual frame with robot simulation
            frame_results = self._process_single_frame(
                images, left_state, right_state, idx,
                raw_ori_left=raw_ori_left,
                raw_ori_right=raw_ori_right,
                raw_pos_left=raw_pos_left,
                raw_pos_right=raw_pos_right,
            )

            log_data = frame_results['log_data']

            # Per-hand valid: hand detected AND IK error within threshold
            hvl = data.get('hand_valid_left')
            hvr = data.get('hand_valid_right')
            err_l = log_data.get('error_left', 0.0)
            err_r = log_data.get('error_right', 0.0)

            # NI zone relaxation: use raw pos error when target in non-interactive zone
            if self.robot == "ACone":
                pos_l = data['ee_pts_left'][idx]
                pos_r = data['ee_pts_right'][idx]
                if self._in_ni_zone(pos_l, "left"):
                    raw_l = log_data.get('raw_pos_error_left', err_l)
                    ori_l = log_data.get('ori_error_left', 0.0)
                    w = self.NI_ORI_WEIGHT_OPEN if gripper_widths['left'][idx] >= self.NI_GRIPPER_WIDTH_THRESHOLD else self.NI_ORI_WEIGHT
                    err_l = max(raw_l, w * ori_l)
                if self._in_ni_zone(pos_r, "right"):
                    raw_r = log_data.get('raw_pos_error_right', err_r)
                    ori_r = log_data.get('ori_error_right', 0.0)
                    w = self.NI_ORI_WEIGHT_OPEN if gripper_widths['right'][idx] >= self.NI_GRIPPER_WIDTH_THRESHOLD else self.NI_ORI_WEIGHT
                    err_r = max(raw_r, w * ori_r)

            hand_ok_l = bool(hvl[idx]) if hvl is not None else True
            hand_ok_r = bool(hvr[idx]) if hvr is not None else True
            hand_det_l = hand_ok_l  # pre-arm_vis, for axes reason codes
            hand_det_r = hand_ok_r

            # arm_vis: hand detected but rendered arm has 0 pixels → invalid
            # robot0 = right arm, robot1 = left arm; check arm OR end-effector mask (mirrors refine)
            arm0_mask = frame_results.get('robot0_mask')
            arm1_mask = frame_results.get('robot1_mask')
            end0_mask = frame_results.get('end0_mask')
            end1_mask = frame_results.get('end1_mask')
            arm_vis_r = ((arm0_mask is not None and np.count_nonzero(arm0_mask) > 0) or
                         (end0_mask is not None and np.count_nonzero(end0_mask) > 0))
            arm_vis_l = ((arm1_mask is not None and np.count_nonzero(arm1_mask) > 0) or
                         (end1_mask is not None and np.count_nonzero(end1_mask) > 0))
            if hand_ok_r and not arm_vis_r:
                hand_ok_r = False
            if hand_ok_l and not arm_vis_l:
                hand_ok_l = False

            ik_ok_l = err_l <= self.TRACKING_ERROR_THRESHOLD
            ik_ok_r = err_r <= self.TRACKING_ERROR_THRESHOLD
            valid_left = ik_ok_l
            valid_right = ik_ok_r

            # Override frame valid: per-hand logic + both_nd
            # Only override tracking-based invalid (keep collision/coverage invalid)
            if frame_results.get('invalid_reason') in ('tracking', None):
                left_good = hand_ok_l and ik_ok_l
                right_good = hand_ok_r and ik_ok_r
                both_nd = not hand_ok_l and not hand_ok_r
                both_nd_ik_ok = both_nd and ik_ok_l and ik_ok_r
                frame_results['is_valid'] = left_good or right_good or both_nd_ik_ok
                if not frame_results['is_valid'] and frame_results.get('invalid_reason') is None:
                    frame_results['invalid_reason'] = 'tracking'
                if not frame_results['is_valid'] and frame_results.get('invalid_reason') == 'tracking':
                    self.twin_robot._reset_to_home()

            # Count validity
            if frame_results['is_valid']:
                n_valid += 1
            else:
                reason = frame_results.get('invalid_reason', 'tracking')
                if reason == 'overlap':
                    n_invalid_overlap += 1
                else:
                    n_invalid_tracking += 1

            # Print progress every 50 frames, or on invalid frames
            if idx % 50 == 0 or not frame_results['is_valid']:
                print_err_l = log_data.get('error_left', float('nan'))
                print_err_r = log_data.get('error_right', float('nan'))
                raw_err_l = log_data.get('raw_pos_error_left', float('nan'))
                raw_err_r = log_data.get('raw_pos_error_right', float('nan'))
                ori_err_l = log_data.get('ori_error_left', float('nan'))
                ori_err_r = log_data.get('ori_error_right', float('nan'))
                tag = "" if frame_results['is_valid'] else " [INVALID]"
                if frame_results.get('invalid_reason') == 'overlap':
                    tag = " [INVALID:overlap]"
                elif frame_results.get('invalid_reason') == 'hand_not_detected':
                    tag = " [INVALID:hand_not_detected]"
                ni_tag = ""
                if self.robot == "ACone":
                    p_l = data['ee_pts_left'][idx]
                    p_r = data['ee_pts_right'][idx]
                    ni_l = self._is_ni(p_l, gripper_widths['left'][idx], "left")
                    ni_r = self._is_ni(p_r, gripper_widths['right'][idx], "right")
                    if ni_l or ni_r:
                        ni_tag = f" [NI:L={ni_l},R={ni_r}]"
                print(f"  [Frame {idx}/{total_frames}] err_L={print_err_l:.4f}(raw={raw_err_l:.4f}) err_R={print_err_r:.4f}(raw={raw_err_r:.4f}) ori_L={ori_err_l:.3f} ori_R={ori_err_r:.3f}{tag}{ni_tag}")
            
            # Convert the actual orientation with _convert_mujoco_ori_to_raw
            ori_actual_l_raw = self._convert_mujoco_ori_to_raw(log_data.get('actual_ori_left', np.full(4, np.nan)), need_rot=False)
            ori_actual_r_raw = self._convert_mujoco_ori_to_raw(log_data.get('actual_ori_right', np.full(4, np.nan)), need_rot=False)

            ori_target_l_raw = self._convert_mujoco_ori_to_raw(left_state.ori_xyzw)
            ori_target_r_raw = self._convert_mujoco_ori_to_raw(right_state.ori_xyzw)
            
            sequence.add_frame(TrainingData(
                frame_idx=idx,
                valid=frame_results['is_valid'], # Overall valid (both hands ok + no overlap/coverage issue)
                valid_left=valid_left,            # Left hand valid (hand detection + IK)
                valid_right=valid_right,          # Right hand valid (hand detection + IK)

                # Target data
                action_pos_left=left_state.pos,
                action_orixyzw_left=ori_target_l_raw,#left_state.ori_xyzw,
                action_pos_right=right_state.pos,
                action_orixyzw_right=ori_target_r_raw,#right_state.ori_xyzw,
                action_gripper_left=(-0.067 - gripper_widths['left'][idx] / 0.032) if self.robot == "ACone" else gripper_actions['left'][idx],
                action_gripper_right=(-0.035 - gripper_widths['right'][idx] / 0.032) if self.robot == "ACone" else gripper_actions['right'][idx],
                gripper_width_left=gripper_widths['left'][idx],
                gripper_width_right=gripper_widths['right'][idx],
                
                # Actual simulation data
                actual_pos_left=log_data.get('actual_pos_left', np.zeros(3)),
                actual_orixyzw_left=ori_actual_l_raw,
                actual_joints_left=log_data.get('actual_joints_left', np.zeros(7)),
                actual_gripper_left=log_data.get('actual_gripper_left', np.zeros(2)),
                base_pos_left=log_data.get('base_pos_left', np.zeros(3)),
                base_ori_left=log_data.get('base_ori_left', np.zeros(4)),
                tracking_error_left=log_data.get('error_left', 0.0),
                
                actual_pos_right=log_data.get('actual_pos_right', np.zeros(3)),
                actual_orixyzw_right=ori_actual_r_raw,
                actual_joints_right=log_data.get('actual_joints_right', np.zeros(7)),
                actual_gripper_right=log_data.get('actual_gripper_right', np.zeros(2)),
                base_pos_right=log_data.get('base_pos_right', np.zeros(3)),
                base_ori_right=log_data.get('base_ori_right', np.zeros(4)),
                tracking_error_right=log_data.get('error_right', 0.0),

                overlap_ratio=frame_results['overlap_ratio'],
                coverage=frame_results['coverage'],
            ))
            
            # Keep saving frames even past the error threshold so the video stays continuous
            img_overlay.append(frame_results['rgb_robot_overlay'].copy())
            execution_logs.append(frame_results['log_data'])
            if "birdview" in self.debug_cameras:
                import mujoco as _mj
                _model = self.twin_robot.model
                _data = self.twin_robot.data
                _scn = self.twin_robot.scn
                _ctx = self.twin_robot.ctx
                _cam = _mj.MjvCamera()
                _cam.type = _mj.mjtCamera.mjCAMERA_FREE
                _cam.lookat[:] = [0.15, 0, 0]
                _cam.distance = 0.8
                _cam.elevation = -90
                _cam.azimuth = 90
                _vopt = _mj.MjvOption()
                for gi in range(6):
                    _vopt.geomgroup[gi] = 1 if gi <= 2 else 0
                    _vopt.sitegroup[gi] = 0
                _vp = _mj.MjrRect(0, 0, 640, 480)
                # Set background to green via fog
                saved_fogrgba = _model.vis.rgba.fog.copy()
                _model.vis.rgba.fog[:] = [0, 0.784, 0, 1]
                _mj.mjv_updateScene(_model, _data, _vopt, _mj.MjvPerturb(),
                                    _cam, _mj.mjtCatBit.mjCAT_ALL, _scn)
                _mj.mjr_render(_vp, _scn, _ctx)
                _rgb = np.zeros((480, 640, 3), dtype=np.uint8)
                _mj.mjr_readPixels(_rgb, None, _vp, _ctx)
                _rgb = np.flipud(_rgb)
                _model.vis.rgba.fog[:] = saved_fogrgba
                # Background is dark gray (sum ~7-25), not pure black
                _bg = (_rgb.astype(np.int32).sum(axis=2) <= 25)
                _rgb[_bg] = [0, 200, 0]
                img_birdview.append(_rgb.astype(np.float64) / 255.0)

            # Pure robot render (green background, same size as overlay)
            overlay_frame = frame_results['rgb_robot_overlay']
            sim_rgb = (frame_results['rgb_img_sim'] * 255).astype(np.uint8)
            robot_mask = frame_results.get('robot_mask')
            gripper_mask = frame_results.get('gripper_mask')
            green_bg = np.full_like(overlay_frame, [0, 200, 0])
            sim_frame = green_bg.copy()
            if robot_mask is not None:
                combined_mask = robot_mask.astype(bool)
                if gripper_mask is not None:
                    combined_mask = combined_mask | gripper_mask.astype(bool)
                # Resize sim_rgb and mask to match overlay size if needed
                oh, ow = overlay_frame.shape[:2]
                sh, sw = sim_rgb.shape[:2]
                if (sh, sw) != (oh, ow):
                    sim_rgb = cv2.resize(sim_rgb, (ow, oh))
                    combined_mask = cv2.resize(
                        combined_mask.astype(np.uint8), (ow, oh),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
                sim_frame[combined_mask] = sim_rgb[combined_mask]
            img_sim_pure.append(sim_frame)

            # Topview render (green background, overhead)
            if hasattr(self.twin_robot, 'render_topview'):
                topview_frame = self.twin_robot.render_topview(ow, oh)
                img_topview.append(topview_frame)

            # ── Mask visualization: red=arm, green=gripper (semi-transparent) ──
            human_base = images['human_imgs'][idx]
            oh, ow = overlay_frame.shape[:2]
            if human_base.shape[:2] != (oh, ow):
                human_base = cv2.resize(human_base, (ow, oh))
            mask_vis = human_base.copy()
            if robot_mask is not None:
                rm_bool = robot_mask.astype(bool)
                if rm_bool.shape[:2] != (oh, ow):
                    rm_bool = cv2.resize(robot_mask.astype(np.uint8), (ow, oh), interpolation=cv2.INTER_NEAREST).astype(bool)
                mask_vis[rm_bool] = (0.5 * human_base[rm_bool].astype(np.float32) +
                                     0.5 * overlay_frame[rm_bool].astype(np.float32)).astype(np.uint8)

                arm_only = rm_bool & ~(gripper_mask.astype(bool) if gripper_mask is not None else np.zeros_like(robot_mask, dtype=bool))
                grip_only = gripper_mask.astype(bool) if gripper_mask is not None else np.zeros_like(robot_mask, dtype=bool)
                if arm_only.shape[:2] != (oh, ow):
                    arm_only = cv2.resize(arm_only.astype(np.uint8), (ow, oh), interpolation=cv2.INTER_NEAREST).astype(bool)
                    grip_only = cv2.resize(grip_only.astype(np.uint8), (ow, oh), interpolation=cv2.INTER_NEAREST).astype(bool)
                overlay_color = np.zeros_like(mask_vis)
                overlay_color[arm_only] = [0, 0, 200]    # Red = arm
                overlay_color[grip_only] = [0, 200, 0]   # Green = gripper
                mask_vis = cv2.addWeighted(mask_vis, 0.7, overlay_color, 0.3, 0)

            original_fidx_mv = self.union_indices[idx]
            if self.robot == "ACone":
                _offset = self.twin_robot._LEFT_ARMBASE_OFFSET
                for side, color, b1n, b2n in [
                    ('left', (0, 255, 0), 'left_link7', 'left_link8'),
                    ('right', (0, 255, 255), 'right_link17', 'right_link18')]:
                    s1 = mujoco.mj_name2id(self.twin_robot.model, mujoco.mjtObj.mjOBJ_SITE, f'{b1n}_tip')
                    s2 = mujoco.mj_name2id(self.twin_robot.model, mujoco.mjtObj.mjOBJ_SITE, f'{b2n}_tip')
                    if s1 < 0 or s2 < 0:
                        continue
                    t1 = self.twin_robot.data.site_xpos[s1] - _offset
                    t2 = self.twin_robot.data.site_xpos[s2] - _offset
                    gw = np.linalg.norm(self.twin_robot.data.site_xpos[s1] - self.twin_robot.data.site_xpos[s2])
                    px1 = self._project_world_to_pixel(t1, original_fidx_mv, mask_vis.shape)
                    px2 = self._project_world_to_pixel(t2, original_fidx_mv, mask_vis.shape)
                    if px1 is not None and px2 is not None:
                        cv2.line(mask_vis, px1, px2, color, 2, cv2.LINE_AA)
                        cv2.circle(mask_vis, px1, 4, color, -1)
                        cv2.circle(mask_vis, px2, 4, color, -1)
                        mid = ((px1[0]+px2[0])//2, (px1[1]+px2[1])//2 - 10)
                        cv2.putText(mask_vis, f"{gw*1000:.1f}mm",
                                    mid, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            else:
                for side, color in [('left', (0, 255, 0)), ('right', (0, 255, 255))]:
                    ee_key = f'ee_pts_{side}'
                    ori_key = f'ee_oris_{side}'
                    if ee_key not in data or idx >= len(data[ee_key]):
                        continue
                    ee_pos = data[ee_key][idx]
                    if np.allclose(ee_pos, 0, atol=1e-5):
                        continue
                    ee_ori = data[ori_key][idx]
                    gw = gripper_widths[side][idx]
                    grasp_axis = ee_ori[:, 2]
                    tip1 = ee_pos + grasp_axis * gw / 2
                    tip2 = ee_pos - grasp_axis * gw / 2
                    px1 = self._project_world_to_pixel(tip1, original_fidx_mv, mask_vis.shape)
                    px2 = self._project_world_to_pixel(tip2, original_fidx_mv, mask_vis.shape)
                    if px1 is not None and px2 is not None:
                        cv2.line(mask_vis, px1, px2, color, 2, cv2.LINE_AA)
                        cv2.circle(mask_vis, px1, 4, color, -1)
                        cv2.circle(mask_vis, px2, 4, color, -1)
                        mid = ((px1[0]+px2[0])//2, (px1[1]+px2[1])//2 - 10)
                        cv2.putText(mask_vis, f"{gw*1000:.1f}mm",
                                    mid, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

            img_mask_vis.append(mask_vis)

            # ── Collect raw mask: 0=bg, 1=arm, 2=gripper ──
            oh, ow = overlay_frame.shape[:2]
            frame_mask = np.zeros((oh, ow), dtype=np.uint8)
            if robot_mask is not None:
                rm = robot_mask.astype(np.uint8)
                if rm.shape[:2] != (oh, ow):
                    rm = cv2.resize(rm, (ow, oh), interpolation=cv2.INTER_NEAREST)
                frame_mask[rm > 0] = 1
            if gripper_mask is not None:
                gm = gripper_mask.astype(np.uint8)
                if gm.shape[:2] != (oh, ow):
                    gm = cv2.resize(gm, (ow, oh), interpolation=cv2.INTER_NEAREST)
                frame_mask[gm > 0] = 2
            all_masks.append(frame_mask)

            # ── EEF axes base frame — text added post-loop after stabilization ──
            axes_frame = frame_results['rgb_robot_overlay'].copy()
            original_fidx = self.union_indices[idx]
            self._draw_eef_axes_overlay(
                axes_frame, original_fidx, data, idx, log_data,
                ori_actual_l_raw, ori_actual_r_raw)
            axes_base_buf.append(axes_frame)
            frame_info_list.append(dict(
                hand_det_l=hand_det_l, hand_det_r=hand_det_r,
                arm_vis_l=arm_vis_l,   arm_vis_r=arm_vis_r,
                ik_ok_l=ik_ok_l,       ik_ok_r=ik_ok_r,
                err_l=err_l,           err_r=err_r,
                valid_left_raw=valid_left,   valid_right_raw=valid_right,
                frame_valid_raw=frame_results['is_valid'],
                overlap=frame_results['overlap_ratio'],
                coverage=frame_results['coverage'],
            ))

        # Summary
        n_invalid = n_invalid_tracking + n_invalid_overlap
        print(f"[RobotInpaint] Frame summary: {n_valid}/{total_frames} valid "
              f"({n_invalid} invalid: {n_invalid_tracking} tracking, {n_invalid_overlap} overlap)"
              f"  valid_rate={n_valid/total_frames:.1%}")

        # Stability erosion:
        # 1. per-hand L/R stabilization
        # 2. recompute frame_invalid from stabilized hands + overlap + coverage
        # 3. frame-level stabilization
        fps = self.current_fps if self.current_fps is not None else self.DEFAULT_FPS
        min_run = max(1, round(0.3 * fps))

        def _erode_invalid(inv: np.ndarray):
            """Flip short valid runs (sandwiched between invalid) to invalid. inv: True=invalid."""
            arr = inv.copy()
            T = len(arr)
            i = 0
            n = 0
            while i < T:
                if not arr[i]:  # start of valid run
                    j = i
                    while j < T and not arr[j]:
                        j += 1
                    run_len = j - i
                    # flip if short AND sequence is not entirely valid (mirrors refine)
                    has_neighbor_invalid = (i > 0) or (j < T)
                    if run_len < min_run and has_neighbor_invalid:
                        arr[i:j] = True
                        n += run_len
                    i = j
                else:
                    i += 1
            return arr, n

        # Step 1: per-hand stabilization
        invalid_l = np.array([not f.valid_left  for f in sequence.frames])
        invalid_r = np.array([not f.valid_right for f in sequence.frames])
        invalid_l, n_l = _erode_invalid(invalid_l)
        invalid_r, n_r = _erode_invalid(invalid_r)

        # Step 2: recompute frame_invalid from stabilized hands + frame-level conditions
        _hvl = data.get('hand_valid_left') if data else None
        _hvr = data.get('hand_valid_right') if data else None
        invalid_frame = invalid_l & invalid_r  # both hands invalid → frame invalid
        for i, f in enumerate(sequence.frames):
            _l_bad = self._has_left and f.tracking_error_left > self.TRACKING_ERROR_THRESHOLD
            _r_bad = self._has_right and f.tracking_error_right > self.TRACKING_ERROR_THRESHOLD
            _hand_ok_l = bool(_hvl[i]) if _hvl is not None else True
            _hand_ok_r = bool(_hvr[i]) if _hvr is not None else True
            _left_good = _hand_ok_l and not _l_bad
            _right_good = _hand_ok_r and not _r_bad
            _both_nd = not _hand_ok_l and not _hand_ok_r
            _both_nd_ik_ok = _both_nd and not _l_bad and not _r_bad
            if not (_left_good or _right_good or _both_nd_ik_ok):
                invalid_frame[i] = True
            if (f.overlap_ratio > self.BIMANUAL_OVERLAP_THRESHOLD or
                    f.coverage > self.ROBOT_COVERAGE_THRESHOLD):
                invalid_frame[i] = True

        # Step 3: frame-level stabilization
        invalid_frame, n_f = _erode_invalid(invalid_frame)

        # Write back
        for fi, frame in enumerate(sequence.frames):
            frame.valid_left  = not bool(invalid_l[fi])
            frame.valid_right = not bool(invalid_r[fi])
            frame.valid       = not bool(invalid_frame[fi])
        sequence._invalidate_cache()
        print(f"[RobotInpaint] merge_short_valid_runs (min_run={min_run}): "
              f"L={n_l} R={n_r} frame={n_f} frames eroded")

        # ── Build refine-style axes visualization (post-stabilization) ──────────
        # Drawn after stabilization so "stabilized" status and final valid flags are known.
        _G = (0, 200, 0); _R = (255, 0, 0); _W = (220, 220, 220)
        _fps = self.current_fps if self.current_fps is not None else self.DEFAULT_FPS

        def _pt(img, txt, x, y, col, scale=0.40):
            cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)

        for fi, (base, info, frame) in enumerate(zip(axes_base_buf, frame_info_list, sequence.frames)):
            f = base.copy()
            H_f, W_f = f.shape[:2]

            # Line 1: frame info
            _pt(f, f"f{fi}/{total_frames}  {_fps:.0f}fps", 5, 14, _W, 0.36)

            # Line 2: frame verdict
            fv_now = frame.valid
            fv_raw = info['frame_valid_raw']
            if not fv_now:
                if not fv_raw:
                    fr = []
                    if not frame.valid_left and not frame.valid_right: fr.append("bothBad")
                    if info['err_l'] > self.TRACKING_ERROR_THRESHOLD: fr.append(f"ikL{info['err_l']:.2f}")
                    if info['err_r'] > self.TRACKING_ERROR_THRESHOLD: fr.append(f"ikR{info['err_r']:.2f}")
                    if info['overlap'] > self.BIMANUAL_OVERLAP_THRESHOLD: fr.append(f"ov{info['overlap']:.0f}")
                    if info['coverage'] > self.ROBOT_COVERAGE_THRESHOLD: fr.append(f"cv{info['coverage']:.2f}")
                    txt = "INVALID: " + " ".join(fr) if fr else "INVALID"
                else:
                    txt = "INVALID (stabilized)"
                _pt(f, txt, 5, 32, _R, 0.46)
            else:
                _pt(f, "FRAME VALID", 5, 32, _G, 0.46)

            # Lines 3-6: per-hand verdict + raw numbers
            for i, side in enumerate(("R", "L")):
                y_v = 52 + i * 28
                y_r = y_v + 14
                if side == "R":
                    bad_now = not frame.valid_right
                    bad_raw = not info['valid_right_raw']
                    det = info['hand_det_r']; vis = info['arm_vis_r']
                    ik_ok = info['ik_ok_r']; ik = info['err_r']
                else:
                    bad_now = not frame.valid_left
                    bad_raw = not info['valid_left_raw']
                    det = info['hand_det_l']; vis = info['arm_vis_l']
                    ik_ok = info['ik_ok_l']; ik = info['err_l']
                col = _R if bad_now else _G
                if bad_now:
                    if bad_raw:
                        reasons = []
                        if not det: reasons.append("nd")
                        if det and not vis: reasons.append("rM")
                        if not ik_ok: reasons.append(f"ik{ik:.2f}")
                        txt = f"{side}: BAD " + " ".join(reasons) if reasons else f"{side}: BAD"
                    else:
                        txt = f"{side}: BAD (stabilized)"
                else:
                    txt = f"{side}: OK"
                _pt(f, txt, 5, y_v, col, 0.44)
                _pt(f, f"  ik={ik:.3f} det={int(det)} vis={int(vis)}", 5, y_r, col, 0.32)

            # Bottom: overlap & coverage
            olap = info['overlap']; cov = info['coverage']
            oc_col = _R if (olap > self.BIMANUAL_OVERLAP_THRESHOLD or
                            cov > self.ROBOT_COVERAGE_THRESHOLD) else _G
            _pt(f, f"overlap={olap:.0f}  cov={cov:.2f}", 5, H_f - 16, oc_col, 0.40)

            # Border: full red = frame invalid; split green/red per hand if frame valid
            if not fv_now:
                f[:3, :] = f[-3:, :] = _R
                f[:, :3] = f[:, -3:] = _R
            else:
                col_r = _R if not frame.valid_right else _G
                col_l = _R if not frame.valid_left  else _G
                hw = W_f // 2
                # left half of image ≈ left arm, right half ≈ right arm (egocentric)
                f[:3, :hw] = col_l;  f[:3, hw:] = col_r
                f[-3:, :hw] = col_l; f[-3:, hw:] = col_r
                f[:, :3] = col_l;    f[:, -3:] = col_r

            img_overlay_axes.append(f)

        return sequence, img_overlay, img_overlay_axes, img_birdview, img_sim_pure, img_topview, img_mask_vis, all_masks, execution_logs
    
    def _process_single_frame(self, images: Dict[str, np.ndarray],
                            left_state: RobotState,
                            right_state: RobotState,
                            idx: int,
                            raw_ori_left=None, raw_ori_right=None,
                            raw_pos_left=None, raw_pos_right=None) -> Optional[Dict[str, np.ndarray]]:
        """
        Process a single frame to generate robot overlay and validate tracking.
        
        Args:
            images: Dictionary containing human images and segmentation data
            left_state: Target state for left robot arm
            right_state: Target state for right robot arm
            idx: Frame index for initialization and logging
            
        Returns:
            Dictionary containing rendered robot overlay and debug camera views,
            or None if tracking error exceeds threshold
        """
        # Prepare robot target state based on configuration
        if self.bimanual_setup == "single_arm":
            if self.target_hand == "left":
                target_state = {
                    "pos": left_state.pos,
                    "ori_xyzw": left_state.ori_xyzw,
                    "gripper_pos": left_state.gripper_pos,
                }
            else:
                target_state = {
                    "pos": right_state.pos,
                    "ori_xyzw": right_state.ori_xyzw,
                    "gripper_pos": right_state.gripper_pos,
                }
        else:
            # Bimanual configuration requires coordinated control.
            # Override absent arm's target to its current MuJoCo position so IK
            # converges instantly (error=0) and doesn't affect the valid arm.
            if not self._has_right:
                _cur_pos = self.twin_robot.data.site_xpos[self.twin_robot._eef_site_0].copy()
                _cur_ori = self.twin_robot.data.site_xmat[self.twin_robot._eef_site_0].reshape(3, 3).copy()
                right_state = self._get_robot_state(_cur_pos, _cur_ori, 0.08, is_left=False)
            if not self._has_left:
                _cur_pos = self.twin_robot.data.site_xpos[self.twin_robot._eef_site_1].copy()
                _cur_ori = self.twin_robot.data.site_xmat[self.twin_robot._eef_site_1].reshape(3, 3).copy()
                left_state = self._get_robot_state(_cur_pos, _cur_ori, 0.08, is_left=True)

            target_state = {
                "pos": [right_state.pos, left_state.pos],
                "ori_xyzw": [right_state.ori_xyzw, left_state.ori_xyzw],
                "gripper_pos": [right_state.gripper_pos, left_state.gripper_pos],
            }

            if self.robot == "ACone" and raw_pos_left is not None and raw_pos_right is not None:
                target_state["ni_left"] = self._is_ni(raw_pos_left, left_state.gripper_pos, "left")
                target_state["ni_right"] = self._is_ni(raw_pos_right, right_state.gripper_pos, "right")

        # Update the camera per frame
        if self.per_frame_extrinsics is not None:
            original_frame_idx = self.union_indices[idx]
            frame_camera_params = self._get_mujoco_camera_params_at_frame(original_frame_idx)
            self.twin_robot.update_camera(frame_camera_params)

        # Move robot to target state and get simulation results
        robot_results = self.twin_robot.move_to_target_state(
            target_state, init=(idx == 0)  # Initialize on first frame
        )

        # Validate tracking accuracy to ensure quality
        is_valid = True
        invalid_reason = None  # 'tracking' or 'overlap'
        if self.bimanual_setup == "single_arm":
            if robot_results['pos_err'] > self.TRACKING_ERROR_THRESHOLD:
                print(f"Tracking error too large at frame {idx}, skipping", robot_results['pos_err'])
                logger.warning(f"Tracking error too large at frame {idx}.")
                is_valid = False
                invalid_reason = 'tracking'
        else:
            # Only check IK error for hands whose base is in a valid position
            # (has_right/has_left). Absent hands have base at [10,±10] — IK
            # error is meaningless and must not invalidate the frame.
            # NI zone relaxation: use raw pos error when target is in non-interactive zone
            left_err = robot_results['left_pos_err']
            right_err = robot_results['right_pos_err']
            if self.robot == "ACone":
                if self._in_ni_zone(raw_pos_left, "left"):
                    w = self.NI_ORI_WEIGHT_OPEN if left_state.gripper_pos >= self.NI_GRIPPER_WIDTH_THRESHOLD else self.NI_ORI_WEIGHT
                    left_err = max(robot_results['left_raw_pos_err'], w * robot_results.get('left_ori_err', 0.0))
                if self._in_ni_zone(raw_pos_right, "right"):
                    w = self.NI_ORI_WEIGHT_OPEN if right_state.gripper_pos >= self.NI_GRIPPER_WIDTH_THRESHOLD else self.NI_ORI_WEIGHT
                    right_err = max(robot_results['right_raw_pos_err'], w * robot_results.get('right_ori_err', 0.0))

            left_err_bad = self._has_left and left_err > self.TRACKING_ERROR_THRESHOLD
            right_err_bad = self._has_right and right_err > self.TRACKING_ERROR_THRESHOLD
            if left_err_bad or right_err_bad:
                is_valid = False
                invalid_reason = 'tracking'

            # Check bimanual overlap via MuJoCo cross-robot contacts (3D collision)
            # Uses detect_cross_contacts() which works with collision-isolated mode:
            # temporarily enables cross-robot collision detection without physics forces.
            cross_contacts = 0
            if hasattr(self.twin_robot, 'detect_cross_contacts'):
                cross_contacts = self.twin_robot.detect_cross_contacts()
            elif hasattr(self.twin_robot, '_geom_ids_0') and hasattr(self.twin_robot, '_geom_ids_1'):
                geom_set_0 = set(self.twin_robot._geom_ids_0)
                geom_set_1 = set(self.twin_robot._geom_ids_1)
                for ci in range(self.twin_robot.data.ncon):
                    c = self.twin_robot.data.contact[ci]
                    g1, g2 = c.geom1, c.geom2
                    if (g1 in geom_set_0 and g2 in geom_set_1) or (g1 in geom_set_1 and g2 in geom_set_0):
                        cross_contacts += 1
            overlap_ratio = float(cross_contacts)
            if cross_contacts > self.BIMANUAL_OVERLAP_THRESHOLD:
                if self.debug:
                    print(f"\n  Frame {idx} ARM OVERLAP: {cross_contacts} cross-contacts")
                is_valid = False
                if invalid_reason is None:
                    invalid_reason = 'overlap'

        # Check robot coverage: if robot mask covers >75% of image, mark invalid
        robot_mask = robot_results.get('robot_mask')
        gripper_mask = robot_results.get('gripper_mask')
        coverage = 0.0
        if robot_mask is not None:
            total_robot = np.count_nonzero(robot_mask)
            if gripper_mask is not None:
                total_robot += np.count_nonzero(gripper_mask & ~robot_mask)
            img_area = robot_mask.shape[0] * robot_mask.shape[1]
            coverage = total_robot / img_area if img_area > 0 else 0
            if coverage > self.ROBOT_COVERAGE_THRESHOLD:
                if self.debug:
                    print(f"\n  Frame {idx} ROBOT TOO LARGE: coverage={coverage:.1%}")
                is_valid = False
                if invalid_reason is None:
                    invalid_reason = 'coverage'

        # Fetch the actual MuJoCo state
        raw_obs = self.twin_robot.get_observations()

        if self.per_frame_extrinsics is None:
            frame_camera_params = self._get_mujoco_camera_params()

        # Build the base overlay and sim_pure images
        if self.use_depth:
            rgb_robot_overlay = self._process_robot_overlay_with_depth(
                images['human_imgs'][idx], images['human_masks'][idx],
                images['imgs_depth'][idx], robot_results)
        else:
            rgb_robot_overlay = self._process_robot_overlay(
                images['human_imgs'][idx], robot_results)

        # Erase pixels of absent arms (base placed far away) from overlay
        # so they never appear in the final output.
        # robot0 = right arm, robot1 = left arm
        human_frame = images['human_imgs'][idx]
        oh, ow = rgb_robot_overlay.shape[:2]
        def _erase_arm(arm_mask_key):
            mask = robot_results.get(arm_mask_key)
            if mask is None:
                return
            mask = mask.astype(bool)
            mh, mw = mask.shape[:2]
            if (mh, mw) != (oh, ow):
                mask = cv2.resize(mask.astype(np.uint8), (ow, oh),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
            # Restore original human pixels where the absent arm was rendered
            hh, hw = human_frame.shape[:2]
            if (hh, hw) != (oh, ow):
                src = cv2.resize(human_frame, (ow, oh))
            else:
                src = human_frame
            rgb_robot_overlay[mask] = src[mask]

        if not self._has_right:
            _erase_arm('robot0_mask')
        if not self._has_left:
            _erase_arm('robot1_mask')

        # ====================================================================
        entities = self._prepare_visualization_entities(
            raw_obs, frame_camera_params, left_state, right_state,
            raw_pos_left, raw_pos_right, raw_ori_left, raw_ori_right
        )

        base_pos_right, base_ori_right = self._get_base_state(0)
        base_pos_left, base_ori_left = self._get_base_state(1)

        log_data = {
            'frame_idx': idx,
            'base_pos_right': base_pos_right,
            'base_ori_right': base_ori_right,
            'base_pos_left': base_pos_left,
            'base_ori_left': base_ori_left
        }

        # Log target poses
        if right_state is not None:
            log_data['target_pos_right'] = right_state.pos# + robot_base
            log_data['target_ori_right'] = right_state.ori_xyzw
            log_data['target_gripper_right'] = right_state.gripper_pos
        if left_state is not None:
            log_data['target_pos_left'] = left_state.pos# + robot_base
            log_data['target_ori_left'] = left_state.ori_xyzw
            log_data['target_gripper_left'] = left_state.gripper_pos

        # Log actual poses and errors
        if self.bimanual_setup == "single_arm":
            robot_name = "robot0"
            err = robot_results.get('pos_err', np.nan)
            ori_err = robot_results.get('ori_err', np.nan)
            active_side = "left" if self.target_hand == "left" else "right"
            log_data[f'actual_pos_{active_side}'] = raw_obs.get(f'{robot_name}_eef_pos', np.full(3, np.nan))
            log_data[f'actual_ori_{active_side}'] = raw_obs.get(f'{robot_name}_eef_quat', np.full(4, np.nan))
            log_data[f'actual_joints_{active_side}'] = raw_obs.get(f'{robot_name}_joint_pos', np.full(7, np.nan))
            log_data[f'actual_gripper_{active_side}'] = raw_obs.get(f'{robot_name}_gripper_qpos', np.full(2, np.nan))
            log_data[f'error_{active_side}'] = err
            log_data[f'ori_error_{active_side}'] = ori_err
        else:
            log_data['actual_pos_right'] = raw_obs.get('robot0_eef_pos', np.full(3, np.nan))
            log_data['actual_ori_right'] = raw_obs.get('robot0_eef_quat', np.full(4, np.nan))
            log_data['actual_joints_right'] = raw_obs.get('robot0_joint_pos', np.full(7, np.nan))
            log_data['actual_gripper_right'] = raw_obs.get('robot0_gripper_qpos', np.full(2, np.nan))
            log_data['error_right'] = right_err
            log_data['ori_error_right'] = robot_results.get('right_ori_err', np.nan)
            log_data['raw_pos_error_right'] = robot_results.get('right_raw_pos_err', np.nan)

            log_data['actual_pos_left'] = raw_obs.get('robot1_eef_pos', np.full(3, np.nan))
            log_data['actual_ori_left'] = raw_obs.get('robot1_eef_quat', np.full(4, np.nan))
            log_data['actual_joints_left'] = raw_obs.get('robot1_joint_pos', np.full(7, np.nan))
            log_data['actual_gripper_left'] = raw_obs.get('robot1_gripper_qpos', np.full(2, np.nan))
            log_data['error_left'] = left_err
            log_data['ori_error_left'] = robot_results.get('left_ori_err', np.nan)
            log_data['raw_pos_error_left'] = robot_results.get('left_raw_pos_err', np.nan)

        output = {
            'rgb_robot_overlay': rgb_robot_overlay,
            'log_data': log_data,
            'is_valid': is_valid,
            'invalid_reason': invalid_reason,
            'overlap_ratio': overlap_ratio,
            'coverage': coverage,
            'rgb_img_sim': robot_results['rgb_img'],
            'robot_mask': robot_results.get('robot_mask'),
            'gripper_mask': robot_results.get('gripper_mask'),
            'robot0_mask': robot_results.get('robot0_mask'),
            'robot1_mask': robot_results.get('robot1_mask'),
            'end0_mask': robot_results.get('end0_mask'),
            'end1_mask': robot_results.get('end1_mask'),
        }

        # 4. Render coordinate frames for the other debug cameras (Birdview)
        for cam in self.debug_cameras:
            cam_img = (robot_results[f"{cam}_img"] * 255).astype(np.uint8)
            if cam == "birdview":
                # Get the Birdview camera projection parameters
                bird_view_params = self._get_camera_view_params(
                    self.twin_robot, "birdview", None, cam_img.shape)

                # Draw all registered entity frames
                cam_img = self._draw_all_entities(cam_img, bird_view_params, entities)

                # Birdview only: draw the camera frustum wireframe
                cam_img = self._draw_camera_frustum(cam_img, bird_view_params, frame_camera_params)
                
            output[f"{cam}_img"] = cam_img

        return output
    
    def _should_skip_processing(self, save_folder: str) -> bool:
        """
        Check if processing should be skipped due to existing output files.

        When ``rerun_invalid_ratio`` is set (0.0–1.0), also checks quality:
        if training_data has invalid frames exceeding that ratio,
        the demo is treated as not-existing so it gets reprocessed.

        Args:
            save_folder: Directory where output files would be saved

        Returns:
            True if processing should be skipped, False otherwise
        """
        if self.skip_existing:
            try:
                with os.scandir(save_folder) as it:
                    existing_files = {entry.name for entry in it if entry.is_file()}
                overlay_name = f"video_overlay_mask_{self.robot}_{self.bimanual_setup}{self._color_suffix}.mp4"
                if overlay_name not in existing_files:
                    return False

                # Quality gate: rerun demos with high invalid ratio
                rerun_threshold = self.cfg.get("rerun_invalid_ratio", None)
                if rerun_threshold is not None:
                    td_name = f"training_data_{self.robot}_{self.bimanual_setup}{self._color_suffix}.npz"
                    td_path = os.path.join(save_folder, td_name)
                    if os.path.exists(td_path):
                        try:
                            valid = np.load(td_path, allow_pickle=True)["valid"]
                            invalid_ratio = 1.0 - (np.sum(valid) / len(valid)) if len(valid) > 0 else 1.0
                            if invalid_ratio >= rerun_threshold:
                                print(f"  [RERUN] {save_folder}/{self.robot}: invalid={invalid_ratio:.1%} >= {rerun_threshold:.0%}, will reprocess")
                                return False
                        except Exception:
                            return False

                print(f"Skipping existing demo {save_folder}")
                return True
            except FileNotFoundError:
                return False
        return False

    def _load_data(self, paths: Paths) -> Dict[str, np.ndarray]:
        """
        Load robot trajectory data from smoothed action files.
        
        Args:
            paths: Paths object containing file locations
            
        Returns:
            Dictionary containing robot trajectory data and frame indices
        """
        if self.bimanual_setup == "single_arm":
            # Get paths based on target hand for single-arm operation
            smoothed_base = getattr(paths, f"smoothed_actions_{self.target_hand}")
            actions_base = getattr(paths, f"actions_{self.target_hand}")
            smoothed_actions_path = str(smoothed_base).replace(".npz", f"_{self.bimanual_setup}.npz")
            actions_path = str(actions_base).replace(".npz", f"_{self.bimanual_setup}.npz")
            
            # Load actual trajectory data for target hand
            ee_pts = np.load(smoothed_actions_path)["ee_pts"]
            ee_oris = np.load(smoothed_actions_path)["ee_oris"]
            
            # Create dummy data for non-target hand 
            dummy_pts = np.zeros((len(ee_pts), 3))
            dummy_oris = np.eye(3)[None, :, :].repeat(len(ee_oris), axis=0)
            
            # Create data dictionary with target hand data and dummy data for other hand
            other_hand = "right" if self.target_hand == "left" else "left"
            actions_data = np.load(actions_path, allow_pickle=True)
            return {
                f'ee_pts_{self.target_hand}': ee_pts,
                f'ee_oris_{self.target_hand}': ee_oris,
                f'ee_pts_{other_hand}': dummy_pts,
                f'ee_oris_{other_hand}': dummy_oris,
                'union_indices': actions_data["union_indices"],
                f'hand_valid_world_{self.target_hand}': actions_data["hand_valid_world"] if "hand_valid_world" in actions_data else None,
            }

        # Load bimanual trajectory data
        smoothed_actions_left_path = str(paths.smoothed_actions_left).split(".npz")[0] + f"_{self.bimanual_setup}.npz"
        smoothed_actions_right_path = str(paths.smoothed_actions_right).split(".npz")[0] + f"_{self.bimanual_setup}.npz"
        actions_left_path = str(paths.actions_left).split(".npz")[0] + f"_{self.bimanual_setup}.npz"

        # Load per-hand validity from hand_processor (for training data annotation)
        hand_detected_left = np.load(str(paths.hand_data_left))["hand_detected"]
        hand_detected_right = np.load(str(paths.hand_data_right))["hand_detected"]

        actions_left_data = np.load(actions_left_path, allow_pickle=True)
        union_indices = actions_left_data["union_indices"]

        # Per-frame hand validity: GT/camera-space detection AND world-space outlier filter
        hand_valid_left = hand_detected_left[union_indices]
        hand_valid_right = hand_detected_right[union_indices]
        if "hand_valid_world" in actions_left_data:
            hand_valid_left = hand_valid_left & actions_left_data["hand_valid_world"]
        actions_right_data = np.load(
            str(paths.actions_right).split(".npz")[0] + f"_{self.bimanual_setup}.npz",
            allow_pickle=True)
        if "hand_valid_world" in actions_right_data:
            hand_valid_right = hand_valid_right & actions_right_data["hand_valid_world"]

        return {
            'ee_pts_left': np.load(smoothed_actions_left_path)["ee_pts"],
            'ee_oris_left': np.load(smoothed_actions_left_path)["ee_oris"],
            'ee_pts_right': np.load(smoothed_actions_right_path)["ee_pts"],
            'ee_oris_right': np.load(smoothed_actions_right_path)["ee_oris"],
            'union_indices': union_indices,
            'hand_detected_left': hand_detected_left,
            'hand_detected_right': hand_detected_right,
            'hand_valid_left': hand_valid_left,
            'hand_valid_right': hand_valid_right,
        }

    def _load_images(self, paths: Paths, union_indices: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Load and index human demonstration images and associated data.

        Args:
            paths: Paths object containing image file locations
            union_indices: Frame indices to extract from full video sequences
            
        Returns:
            Dictionary containing indexed human images, masks, and depth data
        """
        human_imgs = np.array(media.read_video(paths.video_human_inpaint))[union_indices]
        human_masks = np.load(paths.masks_arm)[union_indices]
        target_h, target_w = human_imgs.shape[1], human_imgs.shape[2]

        # Mask resolution must match video — mismatch is a bug in upstream stages
        if human_masks.shape[1:] != (target_h, target_w):
            raise ValueError(
                f"[RobotInpaint] masks_arm shape {human_masks.shape[1:]} does not match "
                f"inpainted video {target_h}x{target_w}. Fix in arm_segmentation or hand_inpaint."
            )

        result = {
            'human_masks': human_masks,
            'human_imgs': human_imgs,
            'imgs_depth': None,
        }
        if self.use_depth:
            imgs_depth = self.load_sampled_depths(paths.depth_path, union_indices)
            # Depth may have different resolution (e.g. depth at original res,
            # video is resized) — auto-resize to match video
            if imgs_depth.shape[1:] != (target_h, target_w):
                logger.info(f"[RobotInpaint] Resizing depth {imgs_depth.shape[1:]} -> ({target_h}, {target_w})")
                resized = np.zeros((len(imgs_depth), target_h, target_w), dtype=imgs_depth.dtype)
                for i in range(len(imgs_depth)):
                    resized[i] = cv2.resize(imgs_depth[i], (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                imgs_depth = resized
            result['imgs_depth'] = imgs_depth
        return result
    
    def _process_gripper_widths(self, paths: Paths, data: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Process gripper distance data into robot action commands.
        
        Args:
            paths: Paths object containing smoothed action file locations
            data: Dictionary containing trajectory data and frame indices
            
        Returns:
            Tuple containing:
                - Dictionary of gripper action commands for each hand
                - Dictionary of gripper width values for each hand
        """
        if self.bimanual_setup == "single_arm":
            # Get the appropriate smoothed actions path based on target hand
            base_path = getattr(paths, f"smoothed_actions_{self.target_hand}")
            smoothed_actions_path = str(base_path).replace(".npz", f"_{self.bimanual_setup}.npz")
            
            # Compute gripper actions and widths from smoothed data
            actions, widths = self._compute_gripper_actions(
                np.load(smoothed_actions_path)["ee_widths"]
            )
            
            # Create return dictionaries with actions for target hand, zeros for the other
            num_indices = len(data['union_indices'])
            other_hand = "right" if self.target_hand == "left" else "left"
            
            return (
                {self.target_hand: actions, other_hand: np.zeros(num_indices)},
                {self.target_hand: widths, other_hand: np.zeros(num_indices)}
            )
        
        # Process bimanual gripper data
        smoothed_actions_left_path = str(paths.smoothed_actions_left).split(".npz")[0] + f"_{self.bimanual_setup}.npz"
        smoothed_actions_right_path = str(paths.smoothed_actions_right).split(".npz")[0] + f"_{self.bimanual_setup}.npz"
        left_actions, left_widths = self._compute_gripper_actions(
            np.load(smoothed_actions_left_path)["ee_widths"]
        )
        right_actions, right_widths = self._compute_gripper_actions(
            np.load(smoothed_actions_right_path)["ee_widths"]
        )
        return {'left': left_actions, 'right': right_actions}, {'left': left_widths, 'right': right_widths}


    def _compute_gripper_actions(self, list_gripper_dist: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert human hand distances to robot gripper widths.

        For most robots: 1:1 physical mapping (hand distance clipped to
        gripper range).

        For robots in GRIPPER_INPUT_RANGE: normalized mapping
        where the human hand input range is linearly mapped to the full
        gripper open/close range.

        Args:
            list_gripper_dist: Array of hand distances in meters

        Returns:
            Tuple of (normalized_actions in [-1, 1], clipped_widths in meters)
        """
        min_width, max_width = MUJOCO_GRIPPER_LIMITS[self.robot]

        if self.robot in GRIPPER_INPUT_RANGE:
            in_min, in_max = GRIPPER_INPUT_RANGE[self.robot]
            clipped_input = np.clip(list_gripper_dist, in_min, in_max)
            t = (clipped_input - in_min) / max(in_max - in_min, 1e-8)
            clipped_dist = min_width + t * (max_width - min_width)
        else:
            clipped_dist = np.clip(list_gripper_dist, min_width, max_width)

        # Normalize to [-1, 1] for action output
        width_range = max_width - min_width
        if width_range > 1e-8:
            normalized_actions = 2.0 * (clipped_dist - min_width) / width_range - 1.0
        else:
            normalized_actions = np.zeros_like(clipped_dist)

        return normalized_actions, clipped_dist
    
    def _get_robot_state(self, ee_pt: np.ndarray, ori_matrix: np.ndarray,
                         gripper_dist: float, is_left: bool) -> RobotState:
        """
        Map the target orientation into the gripper frame.

        Target frame axes: [X_target, Y_target, Z_target]  (hand data)
          X = approach direction, Y = palm normal, Z = grasp axis

        Gripper frame axes: [X_gripper, Y_gripper, Z_gripper]  (MuJoCo attachment_site)

        Mapping (same for all robots, per attachment_site convention Z=approach, Y=finger, X=cross):
          gripper X = -data Y, gripper Y = -data Z, gripper Z = data X
        """
        ori_work = ori_matrix.copy()

        ori_aligned = np.column_stack([
            -ori_work[:, 1],   # gripper X+ <- data -Y
            -ori_work[:, 2],   # gripper Y+ <- data -Z
            ori_work[:, 0],    # gripper Z+ <- data X+
        ])
        ori_xyzw = Rotation.from_matrix(ori_aligned).as_quat(scalar_first=False)

        return RobotState(pos=ee_pt, ori_xyzw=ori_xyzw, gripper_pos=gripper_dist)

    def _convert_mujoco_ori_to_raw(self, mujoco_quat_xyzw: np.ndarray, need_rot: bool = False) -> np.ndarray:
        """
        Inverse transform: undo the gripper frame mapping applied in _get_robot_state.

        Forward: gripper X = -data Y, gripper Y = -data Z, gripper Z = data X
        Inverse: data X = gripper Z, data Y = -gripper X, data Z = -gripper Y
        """
        if np.isnan(mujoco_quat_xyzw).any():
            return np.full(4, np.nan)

        A = Rotation.from_quat(mujoco_quat_xyzw).as_matrix()

        W = np.column_stack([
            A[:, 2],    # data X+ <- gripper Z+
            -A[:, 0],   # data Y+ <- -gripper X
            -A[:, 1],   # data Z+ <- -gripper Y
        ])

        if need_rot:
            # 2. Compensate the URDF mounting offset: rotate -90 deg about the local X axis
            # Matrix effect: [X, Y, Z] -> [X, -Z, Y]
            R_x_minus_90 = np.array([
                [1,  0,  0],
                [0,  0,  1],
                [0, -1,  0]
            ], dtype=np.float64)
            W_compensated = W @ R_x_minus_90
            return Rotation.from_matrix(W_compensated).as_quat(scalar_first=False)
        else:
            return Rotation.from_matrix(W).as_quat(scalar_first=False)
    
    def _process_robot_overlay(self, img: np.ndarray, robot_results: Dict[str, Any]) -> np.ndarray:
        """
        Create robot overlay on human image using segmentation masks.

        Args:
            img: Original human demonstration image
            robot_results: Dictionary containing robot rendering results

        Returns:
            Image with robot overlay applied
        """
        rgb_img_sim = (robot_results['rgb_img'] * 255).astype(np.uint8)
        robot_mask = robot_results['robot_mask'].astype(bool)
        gripper_mask = robot_results['gripper_mask'].astype(bool)

        img_robot_overlay = img.copy()
        overlay_mask = (robot_mask | gripper_mask).astype(bool)

        img_robot_overlay[overlay_mask] = rgb_img_sim[overlay_mask]

        return img_robot_overlay

    def _process_robot_overlay_with_depth(self, img: np.ndarray, hand_mask: np.ndarray,
                                    img_depth: np.ndarray, robot_results: Dict[str, Any]) -> np.ndarray:
        """
        Create robot overlay:
        - Arm: directly paste (no depth occlusion)
        - Gripper: depth-aware occlusion (hide when behind real objects)
        """
        rgb_img_sim = (robot_results['rgb_img'] * 255).astype(np.uint8)
        depth_img_sim = np.squeeze(robot_results['depth_img'])
        robot_mask = robot_results['robot_mask'].astype(np.uint8)
        gripper_mask = robot_results['gripper_mask'].astype(np.uint8)

        target_h, target_w = img.shape[:2]
        if img_depth.shape[:2] != (target_h, target_w):
            img_depth = cv2.resize(img_depth, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        if hand_mask.shape[:2] != (target_h, target_w):
            hand_mask = cv2.resize(hand_mask.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST)

        hand_mask = self._dilate_mask(hand_mask.astype(np.uint8))

        # Arm: always visible
        arm_mask = (robot_mask == 1) & (gripper_mask == 0)

        # Gripper: depth-aware occlusion
        gripper_visible = gripper_mask == 1
        gripper_pixels = gripper_mask == 1
        if gripper_pixels.any():
            depth_occluded = (img_depth < depth_img_sim) & gripper_pixels & (hand_mask == 0)
            gripper_visible[depth_occluded] = False

        overlay_mask = arm_mask | gripper_visible

        img_robot_overlay = img.copy()
        img_robot_overlay[overlay_mask] = rgb_img_sim[overlay_mask]

        return img_robot_overlay


    def _dilate_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Apply morphological dilation to expand mask boundaries.
        
        Args:
            mask: Binary mask to dilate
            
        Returns:
            Dilated binary mask
        """
        kernel = np.ones((5, 5), np.uint8)
        return cv2.dilate(mask, kernel, iterations=1)

    # ------------------------------------------------------------------
    # Style harmonization: make robot rendering match the background
    # ------------------------------------------------------------------

    def _randomize_geom_colors(self, rng: np.random.RandomState, mode: str = "multi") -> None:
        """
        Randomize robot geom colors for domain randomization.

        Args:
            rng: seeded RandomState for reproducible colors
            mode: "multi" — each body/link gets a different random color
                  "uniform" — entire robot uses one random color
        """
        import mujoco as mj
        import colorsys

        model = self.twin_robot.model

        # Group geom IDs by parent body
        body_to_geoms = {}
        for g in range(model.ngeom):
            bid = model.geom_bodyid[g]
            body_to_geoms.setdefault(bid, []).append(g)

        # For uniform mode, sample one color for all bodies
        if mode == "uniform":
            h = rng.uniform(0.0, 1.0)
            s = rng.uniform(0.3, 1.0)
            v = rng.uniform(0.4, 1.0)
            uniform_rgb = colorsys.hsv_to_rgb(h, s, v)

        n_colored = 0
        for bid, geom_ids in body_to_geoms.items():
            body_name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, bid)
            if bid == 0 or body_name is None:
                continue

            if mode == "multi":
                h = rng.uniform(0.0, 1.0)
                s = rng.uniform(0.3, 1.0)
                v = rng.uniform(0.4, 1.0)
                r, g_c, b = colorsys.hsv_to_rgb(h, s, v)
            else:  # uniform
                r, g_c, b = uniform_rgb

            for g in geom_ids:
                model.geom_rgba[g, 0] = r
                model.geom_rgba[g, 1] = g_c
                model.geom_rgba[g, 2] = b
            n_colored += 1

        print(f"  [RobotInpaint] Randomized geom colors ({mode}) for {n_colored} bodies")

    # ------------------------------------------------------------------
    # EEF axes projection helpers (for visual orientation verification)
    # ------------------------------------------------------------------

    def _project_world_to_pixel(self, pt_world: np.ndarray,
                                 original_frame_idx: int,
                                 img_shape: tuple) -> Optional[tuple]:
        """Project a 3-D world point to image pixel (u, v).

        Uses per-frame extrinsics when available, otherwise falls back to
        the static extrinsics from config.  Intrinsics are always taken
        from ``self.intrinsics_dict`` (corresponding to new_w × new_h).
        """
        if self.per_frame_extrinsics is not None:
            R_w2c = self.per_frame_extrinsics['R_w2c'][original_frame_idx]
            t_w2c = self.per_frame_extrinsics['t_w2c'][original_frame_idx]
        else:
            ext = self.extrinsics[0]
            R_c2w = np.array(ext["camera_base_ori"]).reshape(3, 3)
            t_c2w = np.array(ext["camera_base_pos"])
            R_w2c = R_c2w.T
            t_w2c = -R_w2c @ t_c2w

        fx = self.intrinsics_dict["fx"]
        fy = self.intrinsics_dict["fy"]
        cx = self.intrinsics_dict["cx"]
        cy = self.intrinsics_dict["cy"]

        pt_cam = R_w2c @ pt_world + t_w2c
        if pt_cam[2] <= 0.01:
            return None
        u = int(fx * pt_cam[0] / pt_cam[2] + cx)
        v = int(fy * pt_cam[1] / pt_cam[2] + cy)
        h, w = img_shape[:2]
        if 0 <= u < w and 0 <= v < h:
            return (u, v)
        return None

    def _draw_frame_axes(self, img: np.ndarray, pos_world: np.ndarray,
                         ori_matrix_3x3: np.ndarray,
                         original_frame_idx: int,
                         axis_colors, marker_color, label: str,
                         axis_length: float = 0.06, thickness: int = 2):
        """Draw a 3-axis coordinate frame on *img* (RGB, modified in-place)."""
        origin_px = self._project_world_to_pixel(
            pos_world, original_frame_idx, img.shape)
        if origin_px is None:
            return
        cv2.circle(img, origin_px, 4, marker_color, -1, cv2.LINE_AA)

        axis_names = ['X', 'Y', 'Z']
        for i in range(3):
            end_world = pos_world + ori_matrix_3x3[:, i] * axis_length
            end_px = self._project_world_to_pixel(
                end_world, original_frame_idx, img.shape)
            if end_px is not None:
                cv2.arrowedLine(img, origin_px, end_px, axis_colors[i],
                                thickness, tipLength=0.2, line_type=cv2.LINE_AA)
                # Small axis label
                cv2.putText(img, axis_names[i],
                            (end_px[0] + 3, end_px[1] - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.28,
                            axis_colors[i], 1, cv2.LINE_AA)

        # Entity label
        ts, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
        tx, ty = origin_px[0] + 6, origin_px[1] - 8
        cv2.rectangle(img, (tx - 1, ty - ts[1] - 1),
                      (tx + ts[0] + 1, ty + 1), (0, 0, 0), -1)
        cv2.putText(img, label, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, marker_color, 1, cv2.LINE_AA)

    def _draw_eef_axes_overlay(self, img: np.ndarray,
                                original_frame_idx: int,
                                data: dict, idx: int,
                                log_data: dict,
                                ori_actual_l_raw: np.ndarray,
                                ori_actual_r_raw: np.ndarray):
        """Draw target + actual EEF coordinate frames on *img* for both hands.

        Target  = original hand-data orientation (ground truth).
        Actual  = what goes into training data (``actual_orixyzw_*``).
        If the two sets of axes visually align, the orientation pipeline
        (including ``need_rot``) is correct.

        Colors (RGB):
          Target axes  — standard  red / green / blue, thin
          Actual axes  — orange / lime / cyan, thicker
        """
        # RGB axis colours
        ax_target = [(200, 50, 50), (50, 180, 50), (50, 50, 200)]
        ax_actual = [(255, 140, 0), (100, 255, 50), (0, 180, 255)]
        AXIS_LEN = 0.06

        sides = [
            ('right', (0, 230, 230), (0, 180, 180)),   # cyan tones
            ('left',  (230, 0, 230), (180, 0, 180)),    # magenta tones
        ]

        for side, target_marker, actual_marker in sides:
            target_pos = data[f'ee_pts_{side}'][idx]
            if np.allclose(target_pos, 0, atol=1e-5):
                continue

            # ── Target (from original hand-tracking data) ──
            target_R = data[f'ee_oris_{side}'][idx]  # 3×3 world frame
            self._draw_frame_axes(
                img, target_pos, target_R, original_frame_idx,
                ax_target, target_marker,
                f"Tgt_{side[0].upper()}", AXIS_LEN, thickness=1)

            # ── Actual (from MuJoCo, converted back to raw frame) ──
            actual_pos = log_data.get(f'actual_pos_{side}')
            actual_ori_raw = ori_actual_r_raw if side == 'right' else ori_actual_l_raw
            if actual_pos is None or np.isnan(actual_pos).any():
                continue
            if np.isnan(actual_ori_raw).any():
                continue
            # MuJoCo site_xpos is in base_link frame; projection expects armbase frame
            if hasattr(self, 'twin_robot') and hasattr(self.twin_robot, '_LEFT_ARMBASE_OFFSET'):
                actual_pos = actual_pos - self.twin_robot._LEFT_ARMBASE_OFFSET
            actual_R = Rotation.from_quat(actual_ori_raw).as_matrix()
            self._draw_frame_axes(
                img, actual_pos, actual_R, original_frame_idx,
                ax_actual, actual_marker,
                f"Act_{side[0].upper()}", AXIS_LEN, thickness=2)

        # Legend (top-left corner)
        cv2.putText(img, "Thin=Target  Thick=Actual", (5, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)

    def _save_results(self, paths: Paths, sequence: TrainingDataSequence,
                     img_overlay: List[np.ndarray], img_overlay_axes: List[np.ndarray],
                     img_birdview: Optional[List[np.ndarray]] = None,
                     img_sim_pure: Optional[List[np.ndarray]] = None,
                     img_topview: Optional[List[np.ndarray]] = None,
                     img_mask_vis: Optional[List[np.ndarray]] = None,
                     all_masks: Optional[List[np.ndarray]] = None,
                     execution_logs: Optional[List[Dict]] = None,
                     data: Optional[Dict[str, np.ndarray]] = None) -> None:
        """
        Save comprehensive robot inpainting results to disk.
        
        Args:
            paths: Paths object containing output file locations
            sequence: Training data sequence with robot state annotations
            img_overlay: List of robot overlay images
            img_birdview: Optional list of bird's eye view images for analysis
        """
        # Create output directory
        os.makedirs(paths.inpaint_processor, exist_ok=True)

        if len(img_overlay) == 0:
            print("No robot inpainted images, skipping")
            return
        
        # Save main robot-inpainted video
        video_path = str(paths.video_overlay).split(".mkv")[0] + f"_{self.robot}_{self.bimanual_setup}{self._color_suffix}.mp4"
        self._save_video(video_path, img_overlay)
        print(f"[RobotInpaint] Saved overlay video ({len(img_overlay)} frames): {video_path}")

        # Save pure robot render video (black background)
        if img_sim_pure is not None and len(img_sim_pure) > 0:
            sim_video_path = str(paths.video_overlay).split(".mkv")[0] + f"_sim_{self.robot}_{self.bimanual_setup}{self._color_suffix}.mp4"
            self._save_video(sim_video_path, img_sim_pure)

        if img_topview is not None and len(img_topview) > 0:
            topview_path = str(paths.video_overlay).split(".mkv")[0].replace("video_overlay", "video_topview") + f"_sim{self._color_suffix}.mp4"
            self._save_video(topview_path, img_topview)
            logger.info(f"Saved topview video: {topview_path}")

        # Debug-only videos: axes, mask visualization, birdview
        if self.debug:
            # Save EEF-axes overlay video (for orientation verification)
            if img_overlay_axes is not None and len(img_overlay_axes) > 0:
                axes_video_path = str(paths.video_overlay).split(".mkv")[0] + f"_axes_{self.robot}_{self.bimanual_setup}{self._color_suffix}.mp4"
                self._save_video(axes_video_path, img_overlay_axes)
                print(f"[RobotInpaint] Saved axes overlay video ({len(img_overlay_axes)} frames): {axes_video_path}")

            # Save mask visualization video (red=arm, green=gripper)
            if img_mask_vis is not None and len(img_mask_vis) > 0:
                mask_video_path = str(paths.video_overlay).split(".mkv")[0] + f"_mask_{self.robot}_{self.bimanual_setup}{self._color_suffix}.mp4"
                self._save_video(mask_video_path, img_mask_vis)

            # Save bird's eye view video for analysis and debugging
            if img_birdview is not None:
                birdview_path = str(paths.inpaint_processor / f"video_birdview_{self.robot}_{self.bimanual_setup}{self._color_suffix}.mp4")
                self._save_video(birdview_path, img_birdview)
                logger.info(f"Saved birdview video: {birdview_path}")

        # Save raw mask array (always): 0=background, 1=arm, 2=gripper
        if all_masks and len(all_masks) > 0:
            mask_npz_path = str(paths.video_overlay).split(".mkv")[0] + f"_masks_{self.robot}_{self.bimanual_setup}{self._color_suffix}.npz"
            np.savez_compressed(mask_npz_path, mask=np.array(all_masks, dtype=np.uint8))
            print(f"[RobotInpaint] Saved mask arrays: {mask_npz_path}")

        # Save comprehensive training data with robot state annotations
        training_data_path = str(paths.training_data).split(".npz")[0] + f"_{self.robot}_{self.bimanual_setup}{self._color_suffix}.npz"
        # Save sequence first, then re-save with base_search_err appended
        sequence.save(training_data_path)
        # Append extra fields to saved training data
        existing = dict(np.load(training_data_path, allow_pickle=True))
        if hasattr(self, '_base_search_err'):
            existing['base_search_err'] = np.array(self._base_search_err)
        if hasattr(self, '_base_search_time'):
            existing['base_search_time'] = np.array(self._base_search_time)
        existing['source_frame_indices'] = np.asarray(data['union_indices'], dtype=np.int64)
        if data is not None and 'hand_detected_left' in data:
            union_indices = data['union_indices']
            existing['hand_detected_left'] = data['hand_detected_left'][union_indices]
            existing['hand_detected_right'] = data['hand_detected_right'][union_indices]
            existing['both_hands_nd'] = ~data['hand_valid_left'] & ~data['hand_valid_right']
            existing['is_blend'] = self._is_blend
        # ACone: add gripper qpos aligned with real robot leader encoding
        if self.robot == "ACone":
            gw_left = existing['gripper_width_left']
            gw_right = existing['gripper_width_right']
            existing['actual_gripper_align_qpos_left'] = -0.067 - gw_left / 0.032
            existing['actual_gripper_align_qpos_right'] = -0.035 - gw_right / 0.032
        np.savez_compressed(training_data_path, **existing)
        print(f"[RobotInpaint] Saved training data: {training_data_path}")

    def _save_video(self, path: str, frames: List[np.ndarray]) -> None:
        """
        Save video with consistent encoding parameters.
        
        Args:
            path: Output video file path
            frames: List of video frames to save
        """
        media.write_video(
            path, 
            frames, 
            fps=self.current_fps if self.current_fps is not None else self.DEFAULT_FPS, 
            codec=self.DEFAULT_CODEC
        )

    def _get_mujoco_camera_params(self) -> MujocoCameraParams:
        """
        Generate MuJoCo camera parameters from real-world camera calibration.
        
        Returns:
            MujocoCameraParams object with calibrated camera settings
        """
        # Calculate image dimensions and camera intrinsics
        img_w, img_h = self._get_image_dimensions()
        offset = self._calculate_image_offset(img_w, img_h)
        fx, fy, cx, cy = self._get_camera_intrinsics(offset)
        sensor_width, sensor_height = self._calculate_sensor_size(img_w, img_h, fx, fy)

        # Select appropriate camera name based on dataset
        camera_name = "zed" #if self.epic else "frontview"

        v_fov = self.intrinsics_dict.get("v_fov", 0.0)
        if v_fov == 0.0:
            v_fov = float(2 * np.degrees(np.arctan(img_h / (2 * fy))))

        if self.per_frame_extrinsics is not None:
            pos = self.per_frame_extrinsics['t_c2w'][0]        # (3,)
            ori_matrix = self.per_frame_extrinsics['R_c2w'][0]  # (3,3)
            ori = self._convert_real_camera_ori_to_mujoco(ori_matrix.copy())
            
            return MujocoCameraParams(
                name=camera_name,
                pos=pos,
                ori_wxyz=ori,
                fov=v_fov,
                resolution=(img_h, img_w),
                sensorsize=np.array([sensor_width, sensor_height]),
                principalpixel=np.array([img_w / 2 - cx, cy - img_h / 2]),
                focalpixel=np.array([fx, fy])
            )
        else:
            # Extract real-world camera extrinsics and convert to MuJoCo format
            extrinsics = self.extrinsics[0]
            camera_ori_wxyz = self._convert_real_camera_ori_to_mujoco(
                np.array(extrinsics["camera_base_ori"]).reshape(3, 3)
            )

            return MujocoCameraParams(
                name=camera_name,
                pos=extrinsics["camera_base_pos"],
                ori_wxyz=camera_ori_wxyz,
                fov=self.intrinsics_dict["v_fov"],
                resolution=(img_h, img_w),
                sensorsize=np.array([sensor_width, sensor_height]),
                principalpixel=np.array([img_w/2-cx, cy-img_h/2]),
                focalpixel=np.array([fx, fy])
            )
    
    def _get_image_dimensions(self) -> Tuple[int, int]:
        img_w = self.intrinsics_dict["new_w"]
        img_h = self.intrinsics_dict["new_h"]
        return img_w, img_h
    
    def _calculate_image_offset(self, img_w: int, img_h: int) -> int:
        """
        Calculate horizontal image offset for square aspect ratio processing.
        
        Args:
            img_w: Image width in pixels
            img_h: Image height in pixels
            
        Returns:
            Horizontal offset in pixels
        """
        if self.square:
            offset = (img_w - img_h) // 2
        else:
            offset = 0
        return offset
    
    def _get_camera_intrinsics(self, offset: int) -> Tuple[float, float, float, float]:

        fx = self.intrinsics_dict["fx"]
        fy = self.intrinsics_dict["fy"]
        cx = self.intrinsics_dict["cx"] + offset
        cy = self.intrinsics_dict["cy"]

        return fx, fy, cx, cy

    def _calculate_sensor_size(self, img_w: int, img_h: int, fx: float, fy: float) -> Tuple[float, float]:
        """
        Calculate physical sensor dimensions from image resolution and focal length.
        
        Args:
            img_w: Image width in pixels
            img_h: Image height in pixels
            fx: Focal length in x direction (pixels)
            fy: Focal length in y direction (pixels)
            
        Returns:
            Tuple of (sensor_width, sensor_height) in meters
        """
        # sensor_width = img_w / fy / 1000
        # sensor_height = img_h / fx / 1000
        sensor_width = img_w / fx / 1000
        sensor_height = img_h / fy / 1000
        return sensor_width, sensor_height
    
    @staticmethod
    def _convert_real_camera_ori_to_mujoco(camera_ori_matrix: np.ndarray) -> np.ndarray:
        """
        Convert real-world camera orientation to MuJoCo coordinate system.
        
        Args:
            camera_ori_matrix: 3x3 rotation matrix in real-world coordinates
            
        Returns:
            Quaternion in WXYZ format for MuJoCo
        """
        # Apply coordinate system transformation (flip Y and Z axes)
        camera_ori_matrix[:, [1, 2]] = -camera_ori_matrix[:, [1, 2]]
        
        # Convert to quaternion in MuJoCo's WXYZ format
        r = Rotation.from_matrix(camera_ori_matrix)
        camera_ori_wxyz = r.as_quat(scalar_first=True)
        return camera_ori_wxyz
    
    @staticmethod
    def _draw_dashed_line(img, pt1, pt2, color, thickness, dash_length=8):
        """Draw a dashed line."""
        pt1 = np.array(pt1, dtype=float)
        pt2 = np.array(pt2, dtype=float)
        dist = np.linalg.norm(pt2 - pt1)
        if dist < 1:
            return
        direction = (pt2 - pt1) / dist
        n_dashes = int(dist / dash_length)
        
        for i in range(0, n_dashes, 2):
            start = pt1 + direction * i * dash_length
            end = pt1 + direction * min((i + 1) * dash_length, dist)
            cv2.line(img, tuple(start.astype(int)), tuple(end.astype(int)), 
                    color, thickness)

    def _get_camera_view_params(self, twin_robot, camera_name: str,
                                frame_camera_params: Optional[MujocoCameraParams],
                                img_shape: tuple) -> tuple:
        """
        Get the projection parameters of a camera, strictly matching the MuJoCo render.
        (pure MuJoCo version: twin_robot provides model/data directly)

        Key rules:
        - Extrinsics (pos/rot) are always read from model/data, since those are the values used for rendering
        - Intrinsics (K) are rescaled from the render resolution to the resized display resolution

        Returns:
            (cam_pos, cam_rot_matrix, K_matrix, flip_matrix)
        """
        model = twin_robot.model
        data_mj = twin_robot.data
        img_h, img_w = img_shape[:2]
        flip_mat = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])  # MuJoCo -> OpenCV

        if camera_name == "birdview":
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "birdview")
            cam_pos = data_mj.cam_xpos[cam_id].copy()
            cam_rot = data_mj.cam_xmat[cam_id].reshape(3, 3).copy()
            fovy = model.cam_fovy[cam_id]

            # Birdview: the render resolution is img_shape (no extra resize)
            fy = (img_h / 2.0) / np.tan(np.deg2rad(fovy) / 2.0)
            fx = fy  # MuJoCo assumes square pixels
            cx, cy = img_w / 2.0, img_h / 2.0

        else:
            # ============================================================
            # Ego / Frontview camera
            # ============================================================
            # 1. Extrinsics: must be read from model/data, since those are the values used for rendering
            real_cam_name = self.twin_robot.camera_name
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, real_cam_name)
            cam_pos = data_mj.cam_xpos[cam_id].copy()
            cam_rot = data_mj.cam_xmat[cam_id].reshape(3, 3).copy()
            
            # 2. Intrinsics: MuJoCo renders at new_w x new_h, so the JSON values apply directly
            #    If img_w x img_h differs from new_w x new_h, rescale them
            orig_w = self.intrinsics_dict["orig_w"]
            orig_h = self.intrinsics_dict["orig_h"]

            # Values in intrinsics_dict correspond to new_w x new_h
            new_h = self.intrinsics_dict["new_h"]

            # First scale from new to orig
            scale_to_orig = orig_h / new_h  # assumes uniform scaling
            fx_orig = self.intrinsics_dict["fx"] * scale_to_orig
            fy_orig = self.intrinsics_dict["fy"] * scale_to_orig
            cx_orig = self.intrinsics_dict["cx"] * scale_to_orig
            cy_orig = self.intrinsics_dict["cy"] * scale_to_orig
            
            # Then scale from orig to the displayed img_w x img_h
            scale_x = img_w / orig_w
            scale_y = img_h / orig_h
            
            fx = fx_orig * scale_x
            fy = fy_orig * scale_y
            cx = cx_orig * scale_x
            cy = cy_orig * scale_y

        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        return cam_pos, cam_rot, K, flip_mat
    
    def _get_base_state(self, robot_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Get the base position and quaternion (xyzw) in the world frame."""
        model = self.twin_robot.model
        data = self.twin_robot.data
        for candidate in [f"robot{robot_idx}_mount", f"robot{robot_idx}_link0", f"robot{robot_idx}_base"]:
            try:
                body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, candidate)
                if body_id < 0:
                    continue
                pos = data.xpos[body_id].copy()
                quat_wxyz = data.xquat[body_id].copy()
                # MuJoCo uses wxyz; convert to the more common xyzw for consistency
                quat_xyzw = np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
                return pos, quat_xyzw
            except Exception:
                continue
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])



    def _compute_robot_base_positions(self, data: dict) -> tuple:
        import numpy as np
        from scipy.spatial.transform import Rotation
        import time

        start_time = time.time()

        # Fixed base positions from calibration, skip search entirely.
        # Off by default: for raw-video / human-hand data (arx), the human hand
        # positions rarely match the physical ACone base envelope, so calibration
        # bases give unsolvable IK. Base search finds per-demo base positions
        # that keep hands reachable. Set use_calibration_base=true only when the
        # capture was actually recorded on a physical ACone.
        if (self.cfg.get("use_calibration_base", False)
                and self.calibration is not None
                and "left_armbase_offset" in self.calibration):
            ee_pts_right = np.array(data.get('ee_pts_right', []))
            ee_pts_left = np.array(data.get('ee_pts_left', []))
            has_right = len(ee_pts_right) > 0 and np.any(np.abs(ee_pts_right) > 1e-5)
            has_left = len(ee_pts_left) > 0 and np.any(np.abs(ee_pts_left) > 1e-5)
            _LEFT = self.calibration["left_armbase_offset"].copy()
            _RIGHT = _LEFT + self.calibration["left_right_T"][:3, 3]
            _ID_QUAT = np.array([1.0, 0.0, 0.0, 0.0])
            elapsed = time.time() - start_time
            print(f"[BaseSearch] {self.robot}: fixed base from calibration, skipping search ({elapsed:.1f}s)")
            return _RIGHT, _LEFT, _ID_QUAT, _ID_QUAT, 0.0, elapsed, has_right, has_left

        if hasattr(self, 'twin_robot') and self.twin_robot is not None:
            try:
                self.twin_robot.close()
            except:
                pass
            self.twin_robot = None

        self._initialize_robot(n_steps_short=10, n_steps_long=75)

        ee_pts_right = np.array(data.get('ee_pts_right', []))
        ee_pts_left = np.array(data.get('ee_pts_left', []))

        has_right = len(ee_pts_right) > 0 and np.any(np.abs(ee_pts_right) > 1e-5)
        has_left = len(ee_pts_left) > 0 and np.any(np.abs(ee_pts_left) > 1e-5)

        # Per-hand validity masks: filter out carry-forward / neutral frames
        hvl = data.get('hand_valid_left')
        hvr = data.get('hand_valid_right')
        mask_right = hvr if hvr is not None else np.ones(len(ee_pts_right), dtype=bool)
        mask_left  = hvl if hvl is not None else np.ones(len(ee_pts_left), dtype=bool)

        if has_right and mask_right.sum() < 3:
            print(f"[BaseSearch] WARNING: right hand only {mask_right.sum()} valid frames, treating as absent")
            has_right = False
        if has_left and mask_left.sum() < 3:
            print(f"[BaseSearch] WARNING: left hand only {mask_left.sum()} valid frames, treating as absent")
            has_left = False

        if not (has_right or has_left):
            _FAR_RIGHT = np.array([10.0, -10.0, 0.5])
            _FAR_LEFT  = np.array([10.0,  10.0, 0.5])
            _FAR_QUAT  = np.array([1.0, 0.0, 0.0, 0.0])
            return _FAR_RIGHT, _FAR_LEFT, _FAR_QUAT, _FAR_QUAT, 0.0, 0.0, has_right, has_left

        # Maximum kinematic reach per robot (meters)
        # Measured from MuJoCo model: max base-to-attachment_site distance
        # over 5000 random joint configurations within joint limits.
        ARM_REACH = {
            "Panda": 1.272, "UR5e": 1.236, "Sawyer": 1.420,
            "Jaco": 1.200, "Kinova3": 1.337, "IIWA": 1.411,
            "FR3": 1.272, "xArm7": 1.290,
            "UR10e": 1.627, "ViperX": 0.911, "WidowX": 0.787,
            "ARXL5": 0.855, "Piper": 0.883,
            "AlohaAgilex": 0.853,
        }
        reach = ARM_REACH.get(self.robot, 1.0)

        # =========================================================
        # 1. Extract keyframes for IK validation
        # =========================================================
        gripper_actions, gripper_widths = self._process_gripper_widths(self.paths, data)

        def _select_keyframe_indices():
            """Pick representative frame indices covering spatial extremes.
            Only considers frames where the corresponding hand was actually detected."""
            pts_len = len(data['ee_pts_right']) if has_right else len(data['ee_pts_left'])
            if pts_len == 0:
                return []

            idxs = set()

            def _add_extremes(pts, oris, mask):
                """Add keyframes from valid (mask=True) frames only."""
                valid_indices = np.where(mask)[0]
                if len(valid_indices) < 2:
                    if len(valid_indices) == 1:
                        idxs.add(int(valid_indices[0]))
                    return
                # Add start/middle/end of valid range
                idxs.add(int(valid_indices[0]))
                idxs.add(int(valid_indices[len(valid_indices) // 2]))
                idxs.add(int(valid_indices[-1]))
                # Spatial extremes among valid frames
                valid_pts = pts[valid_indices]
                idxs.update(valid_indices[np.argmin(valid_pts, axis=0)].tolist())
                idxs.update(valid_indices[np.argmax(valid_pts, axis=0)].tolist())
                # Displacement / orientation change thresholds
                last_vi = 0
                for vi_idx in range(1, len(valid_indices)):
                    vi = valid_indices[vi_idx]
                    vi_last = valid_indices[last_vi]
                    d = np.linalg.norm(pts[vi] - pts[vi_last])
                    R_diff = oris[vi_last].T @ oris[vi]
                    angle = np.arccos(np.clip((np.trace(R_diff) - 1.0) / 2.0, -1.0, 1.0))
                    if d > 0.05 or angle > 0.35:
                        idxs.add(int(vi))
                        last_vi = vi_idx

            if has_right:
                _add_extremes(data['ee_pts_right'], data['ee_oris_right'], mask_right)
            if has_left:
                _add_extremes(data['ee_pts_left'], data['ee_oris_left'], mask_left)

            # If no keyframes selected (e.g., both masks empty), fall back to start/mid/end
            if not idxs and pts_len > 0:
                idxs = {0, pts_len // 2, pts_len - 1}

            out = sorted(idxs)
            if len(out) > 20:
                out = np.array(out)[np.linspace(0, len(out) - 1, 20, dtype=int)].tolist()
            return out

        def _build_paired_targets(c_idxs):
            """Build (state_dict, right_state, left_state) for each keyframe."""
            targets = []
            for idx in c_idxs:
                rs = self._get_robot_state(
                    data['ee_pts_right'][idx], data['ee_oris_right'][idx],
                    gripper_widths['right'][idx], is_left=False
                ) if has_right else None
                ls = self._get_robot_state(
                    data['ee_pts_left'][idx], data['ee_oris_left'][idx],
                    gripper_widths['left'][idx], is_left=True
                ) if has_left else None

                if self.bimanual_setup == "single_arm":
                    s = ls if self.target_hand == "left" else rs
                    state_dict = {"pos": s.pos, "ori_xyzw": s.ori_xyzw,
                                  "gripper_pos": s.gripper_pos}
                else:
                    safe_r = np.array([10.0, -10.0, 0.5])
                    safe_l = np.array([10.0,  10.0, 0.5])
                    safe_ori = np.array([1.0, 0.0, 0.0, 0.0])
                    state_dict = {
                        "pos":         [rs.pos if rs else safe_r,
                                        ls.pos if ls else safe_l],
                        "ori_xyzw":    [rs.ori_xyzw if rs else safe_ori,
                                        ls.ori_xyzw if ls else safe_ori],
                        "gripper_pos": [rs.gripper_pos if rs else 0.0,
                                        ls.gripper_pos if ls else 0.0],
                    }
                targets.append((state_dict, rs, ls))
            return targets

        key_idxs = _select_keyframe_indices()
        paired_targets = _build_paired_targets(key_idxs)

        centroid_r = np.mean(ee_pts_right[mask_right], axis=0) if has_right else np.zeros(3)
        centroid_l = np.mean(ee_pts_left[mask_left],  axis=0) if has_left  else np.zeros(3)

        # Subsample trajectory points for fast geometric candidate scoring
        # Sample ratio based on frame count: ~1 point per 5 frames
        _GEO_STEP = 5     # one sample per N frames
        _GEO_MIN = 8
        def _subsample_pts(pts):
            n_pts = max(_GEO_MIN, len(pts) // _GEO_STEP)
            if len(pts) <= n_pts:
                return pts
            idxs = np.linspace(0, len(pts) - 1, n_pts, dtype=int)
            return pts[idxs]

        geo_pts_right = _subsample_pts(ee_pts_right[mask_right]) if has_right else ee_pts_right
        geo_pts_left  = _subsample_pts(ee_pts_left[mask_left])  if has_left  else ee_pts_left

        # Camera position for frustum / distance filters
        if self.per_frame_extrinsics is not None:
            _cam_pos = self.per_frame_extrinsics['t_c2w'][0].copy()
            _R_c2w = self.per_frame_extrinsics['R_c2w'][0].copy()
        else:
            _cam_pos = np.zeros(3)
            _R_c2w = np.eye(3)

        # Minimum distance between bimanual bases (scaled by robot size)
        _min_bimanual_dist = max(0.25, min(reach * 0.5, 0.5))

        # =========================================================
        # 2. Geometric candidate generation
        # =========================================================

        # Number of candidates sent to the full sandbox test
        N_SINGLE = 50   # single-arm: no render, can afford more
        N_BIMANUAL = 50  # per side; tested independently now

        def _diverse_topk(cands, k=None):
            """Select top-k candidates with spatial + orientation diversity."""
            if k is None:
                k = N_SINGLE if self.bimanual_setup == "single_arm" else N_BIMANUAL
            if len(cands) <= k:
                return cands

            from collections import defaultdict
            pos_groups = defaultdict(list)
            for c in cands:
                key = tuple(np.round(c['pos'], 2))
                pos_groups[key].append(c)

            oris_per_pos = 2
            group_list = []
            for key, group in pos_groups.items():
                group.sort(key=lambda c: c['score'])
                kept = group[:oris_per_pos]
                group_list.append((kept[0]['score'], key, kept))
            group_list.sort(key=lambda x: x[0])

            if len(group_list) <= k:
                out = []
                for _, _, kept in group_list:
                    out.extend(kept)
                return out[:k]

            min_sep = reach * 0.10
            selected_groups = [group_list[0]]
            for g in group_list[1:]:
                if len(selected_groups) >= k:
                    break
                g_pos = np.array(g[1])
                dists_to_sel = [np.linalg.norm(g_pos - np.array(s[1]))
                                for s in selected_groups]
                if min(dists_to_sel) >= min_sep:
                    selected_groups.append(g)

            if len(selected_groups) < k:
                selected_keys = set(g[1] for g in selected_groups)
                for g in group_list:
                    if len(selected_groups) >= k:
                        break
                    if g[1] not in selected_keys:
                        selected_groups.append(g)

            result = []
            for _, _, kept in selected_groups:
                result.extend(kept)
            result.sort(key=lambda c: c['score'])
            return result[:k]

        def _base_orientation(pos, centroid, pitch_deg, yaw_deg, roll_deg):
            """Compute a base quaternion (wxyz) that 'faces' the centroid."""
            rad = np.radians(pitch_deg)
            up = np.array([0.0, -np.cos(rad), -np.sin(rad)])
            z_ax = up / np.linalg.norm(up)
            look = centroid - pos
            proj = look - np.dot(look, z_ax) * z_ax
            x_ax = (np.array([1.0, 0.0, 0.0]) if np.linalg.norm(proj) < 1e-4
                     else proj / np.linalg.norm(proj))
            y_ax = np.cross(z_ax, x_ax)
            ny = np.linalg.norm(y_ax)
            y_ax = np.array([0.0, 1.0, 0.0]) if ny < 1e-5 else y_ax / ny
            x_ax = np.cross(y_ax, z_ax)
            x_ax /= np.linalg.norm(x_ax)
            R = np.column_stack([x_ax, y_ax, z_ax])
            R = (Rotation.from_rotvec(np.radians(roll_deg) * x_ax).as_matrix()
                 @ Rotation.from_rotvec(np.radians(yaw_deg) * z_ax).as_matrix()
                 @ R)
            return Rotation.from_matrix(R).as_quat(scalar_first=True)

        def _generate_candidates(centroid, side, all_pts):
            """Grid search over (tx, ty, tz) offsets × orientation."""
            sign_x = 1.0 if side == 'right' else -1.0
            cands = []

            # Camera-coord offsets (Y-down, Z-into-scene),
            # transformed to world frame via _R_c2w
            tx_opts = [0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2]
            if swap_sides:
                # Third-person: base at similar height as hands, further from camera
                ty_opts = [-0.3, -0.1, 0.0, 0.1, 0.3, 0.5]
                tz_opts = [0.8, 0.6, 0.4, 0.2, 0.0]
            else:
                # First-person: base below hands (table level), closer to camera
                ty_opts = [-0.1, 0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
                tz_opts = [0.4, 0.2, 0.0, -0.2, -0.4]

            for tx in tx_opts:
                for ty in ty_opts:
                    for tz in tz_opts:
                        offset_cam = np.array([sign_x * tx, ty, tz]) * reach
                        offset_world = _R_c2w @ offset_cam
                        pos = centroid + offset_world

                        # Filter 1 — minimum distance from camera
                        rel_world = pos - _cam_pos
                        if np.linalg.norm(rel_world) < 0.20:
                            continue

                        # Filter 2 — arm reach envelope (check ALL trajectory points)
                        if len(all_pts) > 0:
                            dists = np.linalg.norm(all_pts - pos, axis=1)
                            if np.max(dists) > reach * 0.90 or np.min(dists) < 0.08:
                                continue

                        # ── Soft image-center penalty (replaces hard frustum reject) ──
                        # Penalize candidates that project into the camera's field of view,
                        # as the robot base would occlude the scene.
                        rel_cam = _R_c2w.T @ rel_world
                        if rel_cam[2] > 0.05:
                            angle_h = abs(rel_cam[0] / rel_cam[2])
                            angle_v = abs(rel_cam[1] / rel_cam[2])
                            max_angle = max(angle_h, angle_v)
                            if max_angle < 1.0:
                                # Inside or near FOV — strong penalty, steeper near center
                                center_penalty = (1.0 - max_angle) * 8.0
                            else:
                                # Well outside FOV — small bonus
                                center_penalty = -0.5
                        else:
                            center_penalty = -0.5

                        # Primary: mean distance to trajectory at ~65% reach (IK sweet spot)
                        if len(all_pts) > 0:
                            mean_d = np.mean(dists)
                            reach_ratio = mean_d / reach
                            reach_penalty = abs(reach_ratio - 0.65) * 5.0
                        else:
                            reach_penalty = 0.0

                        for p in [30, 45, 60]:
                            for y in [-45, -20, 0, 20, 45]:
                                for r in [-15, 0, 15]:
                                    try:
                                        quat = _base_orientation(
                                            pos, centroid, p, sign_x * y, sign_x * r)
                                        score = (reach_penalty
                                                 + center_penalty
                                                 + (p - 45) ** 2 / 500.0
                                                 + y ** 2 / 500.0)
                                        cands.append({
                                            'pos': pos.copy(),
                                            'quat': quat,
                                            'desc': f"T{tx:.1f},{ty:.1f},{tz:.1f}_P{p}_Y{y}_R{r}",
                                            'score': score,
                                        })
                                    except Exception:
                                        pass

            cands.sort(key=lambda c: c['score'])

            # Fallback if all candidates were filtered out
            if not cands:
                fb_offset_cam = np.array([sign_x * 0.8, 0.5, -0.2]) * reach
                fb_pos = centroid + _R_c2w @ fb_offset_cam
                fb_quat = _base_orientation(fb_pos, centroid, 45, sign_x * -30, 0)
                cands.append({'pos': fb_pos, 'quat': fb_quat,
                              'desc': "Fallback", 'score': 0})

            return _diverse_topk(cands)

        # Detect third-person (front-facing) camera via EEF orientation.
        # In first-person view, fingers point AWAY from camera (eef_X · cam_Z > 0).
        # In third-person view, fingers point TOWARD camera (eef_X · cam_Z < 0).
        # If >80% of valid frames show third-person pattern, swap left/right
        # candidate generation sides to avoid crossed-arm base placement.
        _cam_x_world = _R_c2w[:, 0]  # camera X axis in world frame
        _cam_z_world = _R_c2w[:, 2]  # camera Z axis in world frame (viewing direction)
        swap_sides = False
        if has_right and has_left:
            ee_oris_r = np.array(data.get('ee_oris_right', []))
            ee_oris_l = np.array(data.get('ee_oris_left', []))
            n_toward_cam = 0
            n_valid = 0
            for i in range(min(len(ee_oris_r), len(ee_oris_l))):
                # Only consider frames where the hand was actually detected
                for ee_ori, hand_mask in [(ee_oris_r[i], mask_right), (ee_oris_l[i], mask_left)]:
                    if i < len(hand_mask) and not hand_mask[i]:
                        continue  # skip carry-forward / neutral frames
                    if np.linalg.norm(ee_ori) < 1e-5:
                        continue  # skip invalid (zero matrix)
                    eef_forward = ee_ori[:, 0]  # EEF X-axis = wrist→finger direction
                    dot = np.dot(eef_forward, _cam_z_world)
                    n_valid += 1
                    if dot < 0:
                        n_toward_cam += 1

            toward_ratio = n_toward_cam / n_valid if n_valid > 0 else 0
            if toward_ratio > 0.8:
                swap_sides = True
                print(f"[BaseSearch] Third-person view detected: {n_toward_cam}/{n_valid} "
                      f"({toward_ratio:.0%}) EEF orientations point toward camera, swapping sides")
            elif toward_ratio > 0.4:
                print(f"[BaseSearch] Note: {toward_ratio:.0%} EEF orientations point toward camera "
                      f"(need >80% to trigger swap)")

        if has_right:
            gen_side_r = 'left' if swap_sides else 'right'
            top_r = _generate_candidates(centroid_r, gen_side_r, geo_pts_right)
        else:
            top_r = [None]

        if has_left:
            gen_side_l = 'right' if swap_sides else 'left'
            top_l = _generate_candidates(centroid_l, gen_side_l, geo_pts_left)
        else:
            top_l = [None]

        print(f"[BaseSearch] candidates  R: {len(top_r)}  L: {len(top_l)}"
              f"{' (sides swapped)' if swap_sides else ''}")

        # =========================================================
        # 3. Full sandbox evaluation (mink IK on keyframes)
        # =========================================================
        def _evaluate(r_cand, l_cand, early_break=0.15, check_side=None):
            """Evaluate a candidate via mink IK on keyframes.
            No rendering — only IK error matters during base search.
            Occlusion/overlap is checked later in per-frame pipeline.
            check_side: None=check all active sides, 'right'/'left'=check only that side."""
            r_pos  = r_cand['pos']  if r_cand else np.array([10.0, -10.0, 0.0])
            r_quat = r_cand['quat'] if r_cand else np.array([1.0, 0.0, 0.0, 0.0])
            l_pos  = l_cand['pos']  if l_cand else np.array([10.0,  10.0, 0.0])
            l_quat = l_cand['quat'] if l_cand else np.array([1.0, 0.0, 0.0, 0.0])

            self.twin_robot.reset()

            if self.bimanual_setup == "single_arm":
                if self.target_hand == "left":
                    self._move_robot_bases(None, l_pos, None, l_quat)
                else:
                    self._move_robot_bases(r_pos, None, r_quat, None)
            else:
                self._move_robot_bases(r_pos, l_pos, r_quat, l_quat)

            # Safe targets for the arm not being tested (so IK doesn't struggle)
            safe_r = np.array([10.0, -10.0, 0.5])
            safe_l = np.array([10.0,  10.0, 0.5])
            safe_ori = np.array([1.0, 0.0, 0.0, 0.0])

            max_err = 0.0
            max_ori_err = 0.0

            for i, (state_dict, rs, ls) in enumerate(paired_targets):
                # For independent arm testing: override the untested arm's target
                # to match its far-away base, so IK doesn't fight an unreachable target.
                if check_side is not None and self.bimanual_setup != "single_arm":
                    state_dict = dict(state_dict)  # shallow copy
                    pos_list = list(state_dict['pos'])
                    ori_list = list(state_dict['ori_xyzw'])
                    grip_list = list(state_dict['gripper_pos'])
                    if check_side == 'right':
                        # Override left arm target to safe position
                        pos_list[1] = safe_l
                        ori_list[1] = safe_ori
                        grip_list[1] = 0.0
                    else:
                        # Override right arm target to safe position
                        pos_list[0] = safe_r
                        ori_list[0] = safe_ori
                        grip_list[0] = 0.0
                    state_dict['pos'] = pos_list
                    state_dict['ori_xyzw'] = ori_list
                    state_dict['gripper_pos'] = grip_list

                # Sequential evaluation: first keyframe init=True, rest init=False
                # This matches per-frame tracking behavior for consistency.
                res = self.twin_robot.move_to_target_state(
                    state_dict, init=(i == 0), render=False)

                if self.bimanual_setup == "single_arm":
                    err = res['pos_err']
                    ori = res.get('ori_err', 0.0)
                else:
                    err = 0.0
                    ori = 0.0
                    if has_right and check_side in (None, 'right'):
                        err = max(err, res['right_pos_err'])
                        ori = max(ori, res.get('right_ori_err', 0.0))
                    if has_left and check_side in (None, 'left'):
                        err = max(err, res['left_pos_err'])
                        ori = max(ori, res.get('left_ori_err', 0.0))

                max_err = max(max_err, err)
                max_ori_err = max(max_ori_err, ori)
                if max_err > early_break:
                    break

            # Fold orientation error into final score (minor: position dominates)
            max_err += max_ori_err * 0.05

            return max_err

        best_err = float('inf')
        best_r, best_l = None, None

        if self.bimanual_setup == "single_arm":
            top = top_l if self.target_hand == 'left' else top_r
            for cand in top:
                rc = cand if self.target_hand == 'right' else None
                lc = cand if self.target_hand == 'left'  else None
                err = _evaluate(rc, lc, early_break=best_err)
                if err < best_err:
                    best_err = err
                    best_r, best_l = rc, lc
                    print(f"  [BaseSearch] {cand['desc']}  err={err:.4f}m {'*' if err < 0.05 else ''}")
                    if best_err < 0.05:
                        break
        else:
            # Bimanual: test each arm independently, then joint-verify top combos
            _INDEP_TOPK = 5  # keep top-k per side for joint verification

            # --- Phase 1: independent screening ---
            r_results = []  # (err, cand)
            if has_right:
                for cand in top_r:
                    eb = r_results[-1][0] if len(r_results) >= _INDEP_TOPK else float('inf')
                    err = _evaluate(cand, None, early_break=eb, check_side='right')
                    r_results.append((err, cand))
                    r_results.sort(key=lambda x: x[0])
                    r_results = r_results[:_INDEP_TOPK]
                print(f"  [BaseSearch] R independent: best={r_results[0][0]:.4f}m (top-{len(r_results)})")

            l_results = []  # (err, cand)
            if has_left:
                for cand in top_l:
                    eb = l_results[-1][0] if len(l_results) >= _INDEP_TOPK else float('inf')
                    err = _evaluate(None, cand, early_break=eb, check_side='left')
                    l_results.append((err, cand))
                    l_results.sort(key=lambda x: x[0])
                    l_results = l_results[:_INDEP_TOPK]
                print(f"  [BaseSearch] L independent: best={l_results[0][0]:.4f}m (top-{len(l_results)})")

            # --- Phase 2: joint verification of top-k × top-k combos ---
            if r_results and l_results:
                combos = []
                for r_err, rc in r_results:
                    for l_err, lc in l_results:
                        diff = rc['pos'] - lc['pos']
                        if np.linalg.norm(diff) < _min_bimanual_dist:
                            continue
                        cam_x_sep = np.dot(diff, _cam_x_world)
                        # Normal: right base should be to the right of left base (cam_x_sep > 0)
                        # Swapped (third-person): right base is to the left (cam_x_sep < 0)
                        if swap_sides:
                            if cam_x_sep > 0.05:  # reject if right base is on the right
                                continue
                        else:
                            if cam_x_sep < 0.05:  # reject if right base is on the left
                                continue
                        combos.append((r_err + l_err, rc, lc))
                combos.sort(key=lambda x: x[0])

                for _, rc, lc in combos:
                    err = _evaluate(rc, lc, early_break=best_err)
                    if err < best_err:
                        best_err = err
                        best_r, best_l = rc, lc
                        print(f"  [BaseSearch] Joint: R:{rc['desc']} | L:{lc['desc']}  err={err:.4f}m {'*' if err < 0.05 else ''}")
                        if best_err < 0.05:
                            break
                print(f"  [BaseSearch] Joint verified {len(combos)} combos, best_err={best_err:.4f}m")
            elif r_results:
                best_r = r_results[0][1]
                best_err = r_results[0][0]
            elif l_results:
                best_l = l_results[0][1]
                best_err = l_results[0][0]

            n_tested = (len(top_r) if has_right else 0) + (len(top_l) if has_left else 0)
            print(f"  [BaseSearch] Total: {n_tested} indep + {len(combos) if (r_results and l_results) else 0} joint")

        if best_r is None and has_right:
            best_r = top_r[0] if top_r and top_r[0] is not None else None
        if best_l is None and has_left:
            best_l = top_l[0] if top_l and top_l[0] is not None else None

        # =========================================================
        # 4. Local refinement (greedy random search with shrinking perturbation)
        # =========================================================
        if 0.05 <= best_err < 0.50 and (best_r or best_l):
            print(f"  [BaseSearch] Refining (err={best_err:.4f}) ...")
            n_refine = 100 if (best_r and best_l) else 60
            patience, no_improve = 25, 0
            for step in range(n_refine):
                # Decrease perturbation over iterations
                t = 1.0 - step / n_refine  # 1.0 → 0.0
                pos_sigma = 0.03 + 0.08 * t   # 0.11 → 0.03
                ang_sigma = 5.0 + 15.0 * t     # 20° → 5°

                nr = best_r.copy() if best_r else None
                nl = best_l.copy() if best_l else None

                # Alternate: perturb only one arm per step (bimanual)
                perturb_right = (best_r is not None) and (best_l is None or step % 2 == 0)
                perturb_left  = (best_l is not None) and (best_r is None or step % 2 == 1)

                if perturb_right and nr:
                    nr['pos'] = best_r['pos'] + np.random.uniform(-pos_sigma, pos_sigma, 3)
                    dr = Rotation.from_euler('xyz', np.random.uniform(-ang_sigma, ang_sigma, 3), degrees=True)
                    nr['quat'] = (dr * Rotation.from_quat(best_r['quat'],
                                  scalar_first=True)).as_quat(scalar_first=True)
                if perturb_left and nl:
                    nl['pos'] = best_l['pos'] + np.random.uniform(-pos_sigma, pos_sigma, 3)
                    dr = Rotation.from_euler('xyz', np.random.uniform(-ang_sigma, ang_sigma, 3), degrees=True)
                    nl['quat'] = (dr * Rotation.from_quat(best_l['quat'],
                                  scalar_first=True)).as_quat(scalar_first=True)
                if nr and nl:
                    diff = nr['pos'] - nl['pos']
                    if np.linalg.norm(diff) < _min_bimanual_dist:
                        continue
                    # Anti-crossing: right base must stay to camera-right of left
                    if np.dot(diff, _cam_x_world) < 0.05:
                        continue
                err = _evaluate(nr, nl, early_break=best_err)
                if err < best_err:
                    best_err = err
                    best_r, best_l = nr, nl
                    no_improve = 0
                    if best_err < 0.04:
                        break
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break

        print(f"[BaseSearch] Done. best_err={best_err:.4f}m  elapsed={time.time() - start_time:.1f}s")

        # For absent arms, place base far from camera so the arm is not visible
        _FAR_RIGHT = np.array([10.0, -10.0, 0.5])
        _FAR_LEFT  = np.array([10.0,  10.0, 0.5])
        _FAR_QUAT  = np.array([1.0, 0.0, 0.0, 0.0])

        return (best_r['pos'] if best_r else _FAR_RIGHT,
                best_l['pos'] if best_l else _FAR_LEFT,
                best_r['quat'] if best_r else _FAR_QUAT,
                best_l['quat'] if best_l else _FAR_QUAT,
                best_err,
                time.time() - start_time,
                has_right,
                has_left)


###################################################################################################



    def visualize_camera_consistency(self, paths, data, save_folder):
        K_real, _ = self._load_camera_intrinsics(paths)
        if K_real is None:
            print("No intrinsics, skip consistency check")
            return

        union_indices = data["union_indices"]
        frame_idx = 0
        original_frame_idx = union_indices[frame_idx]

        # ============================================================
        # Intrinsics: fx/fy/cx/cy in the JSON correspond to new_w x new_h (426x240)
        # ============================================================
        fx = self.intrinsics_dict["fx"]
        fy = self.intrinsics_dict["fy"]
        cx = self.intrinsics_dict["cx"]
        cy = self.intrinsics_dict["cy"]
        new_w = self.intrinsics_dict["new_w"]
        new_h = self.intrinsics_dict["new_h"]

        # ============================================================
        # 1. Real image (new_w x new_h) + projection with the intrinsics
        # ============================================================
        video_frames = np.array(media.read_video(paths.video_left))
        img_real = video_frames[original_frame_idx].copy()
        h_real, w_real = img_real.shape[:2]

        # Resize real image to match intrinsics resolution if needed
        if w_real != new_w or h_real != new_h:
            img_real = cv2.resize(img_real, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            h_real, w_real = new_h, new_w

        if self.per_frame_extrinsics is not None:
            R_c2w = self.per_frame_extrinsics['R_c2w'][original_frame_idx]
            t_c2w = self.per_frame_extrinsics['t_c2w'][original_frame_idx]
        else:
            R_c2w = self.T_cam2robot[:3, :3]
            t_c2w = self.T_cam2robot[:3, 3]
        R_w2c = R_c2w.T
        t_w2c = -R_w2c @ t_c2w

        K_video = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ])

        def project_real(pt_world):
            pt_cam = R_w2c @ pt_world + t_w2c
            if pt_cam[2] <= 0.01:
                return None
            uv = K_video @ pt_cam
            u, v = int(uv[0] / uv[2]), int(uv[1] / uv[2])
            if 0 <= u < w_real and 0 <= v < h_real:
                return (u, v)
            return None

        img_real_draw = img_real.copy()
        self._draw_traj_on_image(img_real_draw, data, frame_idx, project_real)

        # ============================================================
        # 2. MuJoCo render (same new_w x new_h size) + projection with the same intrinsics
        # ============================================================
        # The MuJoCo camera intrinsics are already set for new_w x new_h
        # via _apply_intrinsics, so we render at that resolution directly.
        model = self.twin_robot.model
        data_mj = self.twin_robot.data

        if self.per_frame_extrinsics is not None:
            frame_camera_params = self._get_mujoco_camera_params_at_frame(original_frame_idx)
            self.twin_robot.update_camera(frame_camera_params)

        cam_name = self.twin_robot.camera_name
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)

        # DEBUG: print actual camera params before rendering
        mujoco.mj_forward(model, data_mj)
        print(f"[DEBUG visualize_camera_consistency] cam_name={cam_name} cam_id={cam_id}")
        print(f"  cam_pos: {model.cam_pos[cam_id]}")
        print(f"  cam_quat: {model.cam_quat[cam_id]}")
        print(f"  cam_fovy: {model.cam_fovy[cam_id]}")
        print(f"  cam_sensorsize: {model.cam_sensorsize[cam_id]}")
        print(f"  cam_intrinsic: {model.cam_intrinsic[cam_id]}")
        print(f"  cam_resolution: {model.cam_resolution[cam_id]}")
        print(f"  cam_xpos: {data_mj.cam_xpos[cam_id]}")
        print(f"  cam_xmat: {data_mj.cam_xmat[cam_id].reshape(3,3)}")
        print(f"  offwidth: {model.vis.global_.offwidth}")
        print(f"  offheight: {model.vis.global_.offheight}")
        print(f"  render size: {new_w}x{new_h}")

        # Render at the same resolution as the video (camera intrinsics match)
        img_mj = self.twin_robot.render_arbitrary(new_w, new_h, camera_name=cam_name)

        # Get MuJoCo camera pose for trajectory projection
        mj_cam_pos = data_mj.cam_xpos[cam_id].copy()
        mj_cam_rot = data_mj.cam_xmat[cam_id].reshape(3, 3).copy()
        flip_yz = np.diag([1, -1, -1])

        # ee_pts are in the frame that T_cam2robot maps to (e.g. left_arm_base
        # for ACone).  MuJoCo camera is in worldbody frame.  Offset to align.
        traj_offset = np.zeros(3)
        if hasattr(self.twin_robot, '_LEFT_ARMBASE_OFFSET'):
            traj_offset = self.twin_robot._LEFT_ARMBASE_OFFSET

        def project_mujoco(pt_world):
            pt_cam = mj_cam_rot.T @ (pt_world + traj_offset - mj_cam_pos)
            pt_cv = flip_yz @ pt_cam
            if pt_cv[2] <= 0.01:
                return None
            uv = K_video @ pt_cv
            u, v = int(uv[0] / uv[2]), int(uv[1] / uv[2])
            if 0 <= u < new_w and 0 <= v < new_h:
                return (u, v)
            return None

        img_mj_draw = img_mj.copy()
        self._draw_traj_on_image(img_mj_draw, data, frame_idx, project_mujoco)

        # ============================================================
        # 3. Side by side
        # ============================================================
        separator = np.ones((h_real, 4, 3), dtype=np.uint8) * 255
        combined = np.concatenate([img_real_draw, separator, img_mj_draw], axis=1)

        cv2.putText(combined, "REAL", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(combined, "MUJOCO", (w_real + 14, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

        save_path = os.path.join(save_folder, f"debug_camera_consistency_{self.robot}.png")
        cv2.imwrite(save_path, cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
        print(f"[RobotInpaint] Saved {os.path.basename(save_path)} -> {save_path}")

    def _draw_traj_on_image(self, img, data, frame_idx, project_fn):
        """
        Draw the trajectory plus the current frame axes on an image, for visual comparison.
        Note: img is RGB, so colors are given as RGB values.
        """
        # RGB: X=red, Y=green, Z=blue (matches _visualize_all_coordinate_systems)
        axis_colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]  # RGB: X red, Y green, Z blue
        axis_names = ['X', 'Y', 'Z']
        AXIS_LEN = 0.08
        AXIS_THICK = 2

        configs = [
            ("ee_pts_right", "ee_oris_right", (0, 255, 255), "R", (12, -12), 1),   # cyan in RGB
            ("ee_pts_left", "ee_oris_left", (255, 0, 255), "L", (-25, 18), -1),     # magenta in RGB
        ]

        for pts_key, oris_key, color, label, label_offset, xyz_side in configs:
            if pts_key not in data:
                continue
            pts_3d = np.array(data[pts_key])
            oris_3d = np.array(data[oris_key]) if oris_key in data else None
            T = len(pts_3d)
            if T < 1:
                continue

            # Thin line for the full trajectory
            all_px = [project_fn(pts_3d[k]) for k in range(T)]
            for k in range(T - 1):
                if all_px[k] and all_px[k + 1]:
                    cv2.line(img, all_px[k], all_px[k + 1], color, 1, cv2.LINE_AA)

            # Current frame point: large circle
            cur_px = project_fn(pts_3d[frame_idx])
            if cur_px:
                cv2.circle(img, cur_px, 6, color, -1, cv2.LINE_AA)
                cv2.circle(img, cur_px, 6, (255, 255, 255), 1, cv2.LINE_AA)

                # Label
                tx = cur_px[0] + label_offset[0]
                ty = cur_px[1] + label_offset[1]
                ts, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(img, (tx - 2, ty - ts[1] - 2),
                              (tx + ts[0] + 2, ty + 2), (0, 0, 0), -1)
                cv2.putText(img, label, (tx, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

                # Coordinate frame
                if oris_3d is not None:
                    R_ori = oris_3d[frame_idx]
                    for ax_i in range(3):
                        end_3d = pts_3d[frame_idx] + R_ori[:, ax_i] * AXIS_LEN
                        end_px = project_fn(end_3d)
                        if end_px:
                            cv2.arrowedLine(img, cur_px, end_px,
                                            axis_colors[ax_i], AXIS_THICK,
                                            tipLength=0.15)
                            txt_x = end_px[0] + 4 * xyz_side
                            txt_y = end_px[1] - 3
                            ts2, _ = cv2.getTextSize(axis_names[ax_i],
                                                     cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
                            cv2.rectangle(img, (txt_x - 1, txt_y - ts2[1] - 1),
                                          (txt_x + ts2[0] + 1, txt_y + 1), (0, 0, 0), -1)
                            cv2.putText(img, axis_names[ax_i], (txt_x, txt_y),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                        axis_colors[ax_i], 1, cv2.LINE_AA)

            # Triangle at the start, square at the end
            if all_px[0]:
                cv2.drawMarker(img, all_px[0], color, cv2.MARKER_TRIANGLE_UP, 8, 1)
            if all_px[-1]:
                cv2.drawMarker(img, all_px[-1], color, cv2.MARKER_SQUARE, 8, 1)

    def _visualize_all_coordinate_systems(self, save_path: str, data=None, stage=""):
        """
        Single image: render the MuJoCo scene and overlay frame axes and trajectories.
        (pure MuJoCo version)
        """
        model = self.twin_robot.model
        data_mj = self.twin_robot.data
        mujoco.mj_forward(model, data_mj)

        # ==================================================================================
        # 1. Collect coordinate frames + print to terminal
        # ==================================================================================
        frames_info = []

        # World
        frames_info.append({
            "name": "World", "pos": np.array([0.0, 0.0, 0.0]),
            "R": np.eye(3), "length": 0.25,
            "label_color": (255, 255, 255), "thickness": 3,
        })

        # Camera
        real_cam_name = self.twin_robot.camera_name
        real_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, real_cam_name)
        real_cam_pos = data_mj.cam_xpos[real_cam_id].copy()
        real_cam_rot = data_mj.cam_xmat[real_cam_id].reshape(3, 3).copy()
        cam_display_R = real_cam_rot @ np.diag([1, -1, -1])
        frames_info.append({
            "name": f"Cam({real_cam_name})", "pos": real_cam_pos,
            "R": cam_display_R, "length": 0.20,
            "label_color": (0, 255, 255), "thickness": 2,
            "note": "axes show OpenCV convention: Z=forward, Y=down",
        })

        # Robot Bases
        base_colors = [(0, 165, 255), (255, 165, 0)]
        for robot_idx in range(2):
            side = "R" if robot_idx == 0 else "L"
            acone_base = "right_link11" if robot_idx == 0 else "left_link1"
            for candidate in [f"robot{robot_idx}_base", f"robot{robot_idx}_link0",
                            f"robot{robot_idx}_mount", acone_base]:
                body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, candidate)
                if body_id >= 0:
                    frames_info.append({
                        "name": f"{side}_Base",
                        "pos": data_mj.xpos[body_id].copy(),
                        "R": data_mj.xmat[body_id].reshape(3, 3).copy(),
                        "length": 0.18,
                        "label_color": base_colors[robot_idx], "thickness": 2,
                    })
                    break

        # EEFs
        eef_colors = [(0, 255, 0), (255, 0, 255)]
        for robot_idx in range(2):
            side = "R" if robot_idx == 0 else "L"
            acone_eef = "attachment_site_right" if robot_idx == 0 else "attachment_site"
            for candidate in [f"robot{robot_idx}_grip_site", f"gripper{robot_idx}_grip_site",
                            f"robot{robot_idx}_ee", f"grip{robot_idx}_site",
                            f"robot{robot_idx}_attachment_site", acone_eef]:
                site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, candidate)
                if site_id >= 0:
                    frames_info.append({
                        "name": f"{side}_EEF",
                        "pos": data_mj.site_xpos[site_id].copy(),
                        "R": data_mj.site_xmat[site_id].reshape(3, 3).copy(),
                        "length": 0.10,
                        "label_color": eef_colors[robot_idx], "thickness": 2,
                    })
                    break

        # ==================================================================================
        # 2. Set up the god-view camera + render
        # ==================================================================================
        r0_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_base")
        if r0_id < 0:
            r0_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_link11")
        r1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot1_base")
        if r1_id < 0:
            r1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_link1")
        r0_pos = data_mj.xpos[r0_id].copy() if r0_id >= 0 else np.zeros(3)
        r1_pos = data_mj.xpos[r1_id].copy() if r1_id >= 0 else np.zeros(3)
        center = (r0_pos + r1_pos) / 2.0 + np.array([0.0, 0.0, 0.2])
        if self.robot == "ACone":
            cam_pos_world = center + np.array([1.5, 0.3, 1.2])
        else:
            cam_pos_world = center + np.array([-1.8, -0.8, 1.5])
        R_c2w = self._get_lookat_rotation(cam_pos_world, center)
        god_quat = Rotation.from_matrix(R_c2w).as_quat(scalar_first=True)
        god_fovy = 60.0

        birdview_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "birdview")
        cam_id = birdview_id if birdview_id >= 0 else 0

        # Back up and hijack the camera
        orig = (model.cam_pos[cam_id].copy(),
                model.cam_quat[cam_id].copy(),
                model.cam_fovy[cam_id].copy(),
                model.cam_sensorsize[cam_id].copy(),
                model.cam_intrinsic[cam_id].copy(),
                model.cam_resolution[cam_id].copy())

        model.cam_pos[cam_id] = cam_pos_world
        model.cam_quat[cam_id] = god_quat
        model.cam_fovy[cam_id] = god_fovy
        # Clear sensorsize so MuJoCo uses fovy instead of intrinsics
        model.cam_sensorsize[cam_id] = [0, 0]
        model.cam_intrinsic[cam_id] = [0, 0, 0, 0]
        model.cam_resolution[cam_id] = [0, 0]
        mujoco.mj_forward(model, data_mj)

        render_W, render_H = 1920, 1080
        img_rgb = self.twin_robot.render_arbitrary(render_W, render_H, camera_id=cam_id)
        img_draw = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        # Restore
        model.cam_pos[cam_id] = orig[0]
        model.cam_quat[cam_id] = orig[1]
        model.cam_fovy[cam_id] = orig[2]
        model.cam_sensorsize[cam_id] = orig[3]
        model.cam_intrinsic[cam_id] = orig[4]
        model.cam_resolution[cam_id] = orig[5]
        mujoco.mj_forward(model, data_mj)

        # ==================================================================================
        # 3. Projection helper
        # ==================================================================================
        fy = (render_H / 2.0) / np.tan(np.deg2rad(god_fovy) / 2.0)
        K = np.array([[fy, 0, render_W / 2.0],
                    [0, fy, render_H / 2.0],
                    [0, 0, 1]])
        flip_yz = np.diag([1, -1, -1])

        def project(pt_world):
            pt_cam = R_c2w.T @ (pt_world - cam_pos_world)
            pt_cv = flip_yz @ pt_cam
            if pt_cv[2] <= 0.01:
                return None
            uv = K @ pt_cv
            u, v = int(uv[0] / uv[2]), int(uv[1] / uv[2])
            if 0 <= u < render_W and 0 <= v < render_H:
                return (u, v)
            return None
        
        for frame in frames_info:
            if "EEF" not in frame["name"]:
                continue
            px = project(frame["pos"])
            if px is None:
                continue
            # Draw a semi-transparent gray disc around the EEF
            overlay_bg = img_draw.copy()
            cv2.circle(overlay_bg, px, 80, (60, 60, 60), -1)
            cv2.addWeighted(overlay_bg, 0.4, img_draw, 0.6, 0, img_draw)

        # ==================================================================================
        # 4. Draw coordinate frames (offset the draw position when frames are too close)
        # ==================================================================================
        axis_colors_bgr = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # X=R, Y=G, Z=B
        axis_labels = ['X', 'Y', 'Z']

        drawn_positions = []
        for fi, frame in enumerate(frames_info):
            pos_draw = frame["pos"].copy()

            # If too close to an already drawn frame, shift along Y to separate them
            for dp in drawn_positions:
                if np.linalg.norm(pos_draw - dp) < 0.05:
                    pos_draw = pos_draw + np.array([0.0, 0.08 * (fi + 1), 0.0])
                    break
            drawn_positions.append(pos_draw)

            origin_px = project(pos_draw)
            if origin_px is None:
                continue

            R = frame["R"]
            # L = frame["length"]
            # thick = frame["thickness"]
            name = frame["name"]

            if "EEF" in name:
                L = 0.06
                thick = 2
                font_scale = 0.3
                font_thick = 1
                label_font_scale = 0.35
                label_font_thick = 1
            else:
                L = frame["length"]
                thick = frame["thickness"]
                font_scale = 0.45
                font_thick = 1
                label_font_scale = 0.55
                label_font_thick = 2
                
            # Draw the axes - each axis starts slightly offset along itself instead of from a shared point
            for i in range(3):
                end_3d = pos_draw + R[:, i] * L
                end_px = project(end_3d)
                if end_px is None:
                    continue

                # Offset the start point a bit along the axis so the three axes stay separated
                offset_3d = pos_draw + R[:, i] * L * 0.15
                start_px = project(offset_3d)
                if start_px is None:
                    start_px = origin_px

                color_i = axis_colors_bgr[i]
                cv2.line(img_draw, start_px, end_px, color_i, thick, cv2.LINE_AA)
                # Draw the arrow head only at the tip
                arrow_start = (int(start_px[0] + (end_px[0]-start_px[0])*0.6),
                               int(start_px[1] + (end_px[1]-start_px[1])*0.6))
                cv2.arrowedLine(img_draw, arrow_start, end_px, color_i, thick, tipLength=0.25)

                # Place the text past the arrow tip
                dx = end_px[0] - start_px[0]
                dy = end_px[1] - start_px[1]
                arrow_len = max(np.sqrt(dx*dx + dy*dy), 1)
                txt_x = int(end_px[0] + dx / arrow_len * 18)
                txt_y = int(end_px[1] + dy / arrow_len * 18)
                txt = axis_labels[i]
                ts, _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
                txt_x -= ts[0] // 2
                txt_y += ts[1] // 2
                cv2.rectangle(img_draw, (txt_x - 2, txt_y - ts[1] - 2),
                              (txt_x + ts[0] + 2, txt_y + 2), (0, 0, 0), -1)
                cv2.putText(img_draw, txt, (txt_x, txt_y),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                            color_i, font_thick, cv2.LINE_AA)

            # Mark the origin with a small white dot
            cv2.circle(img_draw, origin_px, 3, (255, 255, 255), -1)

            # Put the name label right below the origin
            lc = frame["label_color"]
            ts, _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, label_font_scale, label_font_thick)
            tx = origin_px[0] - ts[0] // 2
            ty = origin_px[1] + 30
            cv2.rectangle(img_draw, (tx - 2, ty - ts[1] - 2),
                          (tx + ts[0] + 2, ty + 2), (0, 0, 0), -1)
            cv2.putText(img_draw, name, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, label_font_scale, lc, label_font_thick, cv2.LINE_AA)

        # ==================================================================================
        # 5. Draw trajectories
        # ==================================================================================
        if data is not None:
            traj_configs = []
            traj_offset = np.zeros(3)
            if self.calibration is not None and "left_armbase_offset" in self.calibration:
                traj_offset = self.calibration["left_armbase_offset"]
            if "ee_pts_right" in data and np.array(data["ee_pts_right"]).ndim == 2:
                traj_configs.append({
                    "pts": np.array(data["ee_pts_right"]) + traj_offset,
                    "oris": np.array(data["ee_oris_right"]) if "ee_oris_right" in data else None,
                    "color": (0, 255, 255),
                    "label": "R",
                    "label_offset": (12, -12),
                    "xyz_side": 1,
                })
            if "ee_pts_left" in data and np.array(data["ee_pts_left"]).ndim == 2:
                traj_configs.append({
                    "pts": np.array(data["ee_pts_left"]) + traj_offset,
                    "oris": np.array(data["ee_oris_left"]) if "ee_oris_left" in data else None,
                    "color": (255, 0, 255),
                    "label": "L",
                    "label_offset": (-25, 18),
                    "xyz_side": -1,
                })

            AXIS_LEN = 0.08
            AXIS_THICK = 2
            axis_colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
            axis_names = ['X', 'Y', 'Z']

            for cfg in traj_configs:
                pts_3d = cfg["pts"]
                oris_3d = cfg["oris"]
                color = cfg["color"]
                label = cfg["label"]
                label_offset = cfg["label_offset"]
                xyz_side = cfg["xyz_side"]
                T = len(pts_3d)
                if T < 1:
                    continue

                # Thin line for the full trajectory
                all_px = [project(pts_3d[k]) for k in range(T)]
                for k in range(T - 1):
                    if all_px[k] and all_px[k + 1]:
                        cv2.line(img_draw, all_px[k], all_px[k + 1],
                                 color, 1, cv2.LINE_AA)

                # Start dot + label
                if all_px[0]:
                    cv2.circle(img_draw, all_px[0], 5, color, -1, cv2.LINE_AA)
                    cv2.circle(img_draw, all_px[0], 5, (255, 255, 255), 1, cv2.LINE_AA)
                    tx = all_px[0][0] + label_offset[0]
                    ty = all_px[0][1] + label_offset[1]
                    ts, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                    cv2.rectangle(img_draw, (tx - 2, ty - ts[1] - 2),
                                  (tx + ts[0] + 2, ty + 2), (0, 0, 0), -1)
                    cv2.putText(img_draw, label, (tx, ty),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

                # Small square at the end
                if all_px[-1]:
                    cv2.drawMarker(img_draw, all_px[-1], color,
                                   cv2.MARKER_SQUARE, 8, 1)

                # Frame axes at the start point + xyz labels
                if oris_3d is not None and all_px[0]:
                    R_ori = oris_3d[0]
                    px = all_px[0]
                    for ax_i in range(3):
                        end_3d = pts_3d[0] + R_ori[:, ax_i] * AXIS_LEN
                        end_px = project(end_3d)
                        if end_px:
                            cv2.arrowedLine(img_draw, px, end_px,
                                            axis_colors[ax_i], AXIS_THICK,
                                            tipLength=0.15)
                            txt = axis_names[ax_i]
                            txt_x = end_px[0] + 4 * xyz_side
                            txt_y = end_px[1] - 3
                            ts, _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
                            cv2.rectangle(img_draw, (txt_x - 1, txt_y - ts[1] - 1),
                                          (txt_x + ts[0] + 1, txt_y + 1), (0, 0, 0), -1)
                            cv2.putText(img_draw, txt, (txt_x, txt_y),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                        axis_colors[ax_i], 1, cv2.LINE_AA)

        # ==================================================================================
        # 6. Bottom-left: orientation reference + legend
        # ==================================================================================
        # Mini frame: screen projection of the MuJoCo world XYZ axes for the current view
        ref_cx, ref_cy = 80, render_H - 80
        arrow_len = 50
        for i, (aname, acolor) in enumerate(zip(['X', 'Y', 'Z'], axis_colors_bgr)):
            world_dir = np.zeros(3)
            world_dir[i] = 0.3
            p0 = project(center)
            p1 = project(center + world_dir)
            if p0 and p1:
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                norm = np.sqrt(dx * dx + dy * dy)
                if norm > 1e-3:
                    dx_n = int(dx / norm * arrow_len)
                    dy_n = int(dy / norm * arrow_len)
                    end = (ref_cx + dx_n, ref_cy + dy_n)
                    cv2.arrowedLine(img_draw, (ref_cx, ref_cy), end,
                                    acolor, 2, tipLength=0.25)
                    cv2.putText(img_draw, aname, (end[0] + 5, end[1] + 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, acolor, 1, cv2.LINE_AA)

        # Legend (top right)
        legend_x = render_W - 420
        legend_y = 90
        legend_items = [
            ("Red=X  Green=Y  Blue=Z", (200, 200, 200)),
        ] + [(f"{f['name']}", f['label_color']) for f in frames_info]

        for text, color in legend_items:
            cv2.putText(img_draw, text, (legend_x, legend_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            legend_y += 20

        # ==================================================================================
        # 7. Title bar + save
        # ==================================================================================
        overlay = img_draw.copy()
        cv2.rectangle(overlay, (0, 0), (render_W, 70), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, img_draw, 0.5, 0, img_draw)
        cv2.putText(img_draw, stage, (20, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, img_draw)


    def _prepare_visualization_entities(self, raw_obs, frame_camera_params, 
                                        left_state, right_state,
                                        raw_pos_left, raw_pos_right, 
                                        raw_ori_left, raw_ori_right) -> List[tuple]:
        """
        Collect all 3D coordinate-frame entities to render for the current frame.
        All coordinates are in the absolute MuJoCo world frame.

        Return format: List[(label, pos, rot_matrix, color_bgr, is_dashed, axis_length)]
        """
        entities = []
        model = self.twin_robot.model
        data_mj = self.twin_robot.data

        # ================== 1. World origin ==================
        entities.append(("World", np.zeros(3), np.eye(3), (255, 255, 255), False, 0.15))

        # ================== 2. Robot Base(s) ==================
        base_configs = [
            (0, "R_Base", (0, 165, 255)),
            (1, "L_Base", (255, 165, 0)),
        ]
        for robot_idx, label, color in base_configs:
            for candidate in [f"robot{robot_idx}_base", f"robot{robot_idx}_link0",
                            f"robot{robot_idx}_mount"]:
                body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, candidate)
                if body_id >= 0:
                    pos = data_mj.xpos[body_id].copy()
                    rot = data_mj.xmat[body_id].reshape(3, 3).copy()
                    entities.append((label, pos, rot, color, False, 0.12))
                    break

        # ================== 3. Ego camera ==================
        real_cam_name = self.twin_robot.camera_name
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, real_cam_name)
        ego_pos = data_mj.cam_xpos[cam_id].copy()
        ego_rot = data_mj.cam_xmat[cam_id].reshape(3, 3).copy()
        # Display with the OpenCV convention for readability (Z=forward, Y=down)
        ego_display_rot = ego_rot @ np.diag([1, -1, -1])
        entities.append(("EgoCam", ego_pos, ego_display_rot, (0, 255, 255), False, 0.12))

        # ================== 4. Actual MuJoCo EEF ==================
        eef_configs = [
            ("robot0", "R_act", (0, 200, 0)),
            ("robot1", "L_act", (200, 0, 200)),
        ]
        for robot_name, label, color in eef_configs:
            eef_pos = raw_obs.get(f'{robot_name}_eef_pos')
            eef_quat = raw_obs.get(f'{robot_name}_eef_quat')
            if eef_pos is not None and eef_quat is not None:
                eef_rot = Rotation.from_quat(eef_quat, scalar_first=False).as_matrix()
                entities.append((label, eef_pos.copy(), eef_rot, color, False, 0.08))

        # ================== 5. Target EEF ==================
        robot_base = self.twin_robot.robot_base_pos

        if right_state is not None:
            target_pos_r = right_state.pos + robot_base  # to absolute coordinates
            target_ori_r = Rotation.from_quat(right_state.ori_xyzw, scalar_first=False).as_matrix()
            entities.append(("R_tgt", target_pos_r, target_ori_r, (0, 100, 180), True, 0.06))

        if left_state is not None:
            target_pos_l = left_state.pos + robot_base
            target_ori_l = Rotation.from_quat(left_state.ori_xyzw, scalar_first=False).as_matrix()
            entities.append(("L_tgt", target_pos_l, target_ori_l, (180, 100, 0), True, 0.06))

        # ================== 6. Raw input data points ==================
        # raw_pos_left/right are already in the world frame (shared with MuJoCo)
        # Draw them directly to compare against the _get_robot_state transform
        if raw_pos_right is not None and raw_ori_right is not None:
            entities.append(("R_raw", raw_pos_right.copy() + robot_base, 
                            raw_ori_right.copy(), (100, 255, 255), True, 0.05))
        
        if raw_pos_left is not None and raw_ori_left is not None:
            entities.append(("L_raw", raw_pos_left.copy() + robot_base, 
                            raw_ori_left.copy(), (255, 100, 255), True, 0.05))

        return entities


    def _draw_all_entities(self, img: np.ndarray, view_params: tuple, 
                        entities: List[tuple]) -> np.ndarray:
        """
        Generic drawing helper: render every entity frame with bounds checking.
        """
        img_draw = img.copy()
        cam_pos, cam_rot, K, flip_mat = view_params
        img_h, img_w = img_draw.shape[:2]

        for label, pos, rot, color, dashed, axis_len in entities:
            if pos is None or rot is None:
                continue
            
            # Quick visibility check: is the origin inside the image?
            p_cam = cam_rot.T @ (pos - cam_pos)
            p_cv = flip_mat @ p_cam
            if p_cv[2] <= 0.01:
                continue
            
            uv = K @ p_cv
            u, v = uv[0] / uv[2], uv[1] / uv[2]
            
            # Loose bounds check so frames may partially fall outside the image
            margin = max(img_w, img_h) * 0.5
            if u < -margin or u > img_w + margin or v < -margin or v > img_h + margin:
                continue
            
            self._draw_axes_at_pose(
                img=img_draw,
                pos_world=pos,
                R_world=rot,
                cam_pos=cam_pos,
                cam_rot=cam_rot,
                K=K,
                flip_mat=flip_mat,
                axis_length=axis_len,
                line_width=2 if not dashed else 1,
                label=label,
                label_color=color,
                dashed=dashed
            )
        return img_draw


    def _draw_axes_at_pose(self, img, pos_world, R_world,
                        cam_pos, cam_rot, K, flip_mat,
                        axis_length=0.08, line_width=2,
                        label="", label_color=(255, 255, 255),
                        dashed=False):
        """
        Draw one coordinate frame on the image, with numerical stability checks.
        """
        img_h, img_w = img.shape[:2]

        # Project the origin
        p_cam = cam_rot.T @ (pos_world - cam_pos)
        
        p_cv = flip_mat @ p_cam
        
        if p_cv[2] <= 0.01:
            return
        
        uv_origin = K @ p_cv
        origin_2d = (uv_origin[:2] / uv_origin[2]).astype(int)
        
        # Check that the origin is within a reasonable range
        margin = max(img_w, img_h)
        if (abs(origin_2d[0]) > margin * 2 or abs(origin_2d[1]) > margin * 2):
            return
        
        origin = tuple(origin_2d)
        
        axis_colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # X=R, Y=G, Z=B
        axis_labels = ['X', 'Y', 'Z']
        
        for ax_i in range(3):
            # Axis endpoint in the world frame
            axis_dir_world = R_world[:, ax_i]
            end_world = pos_world + axis_dir_world * axis_length

            # Project into the camera frame
            e_cam = cam_rot.T @ (end_world - cam_pos)
            e_cv = flip_mat @ e_cam
            
            if e_cv[2] <= 0.01:
                continue
            
            uv_end = K @ e_cv
            end_2d = (uv_end[:2] / uv_end[2]).astype(int)
            
            # Check that the endpoint is within a reasonable range
            if abs(end_2d[0]) > margin * 2 or abs(end_2d[1]) > margin * 2:
                continue
            
            end_pt = tuple(end_2d)
            
            if dashed:
                self._draw_dashed_line(img, origin, end_pt, axis_colors[ax_i], line_width)
            else:
                cv2.arrowedLine(img, origin, end_pt, axis_colors[ax_i], line_width, tipLength=0.2)
            
            # Put the axis label next to the arrow tip
            txt_x = end_pt[0] + 5
            txt_y = end_pt[1] - 5
            # Keep the text inside the image
            txt_x = np.clip(txt_x, 0, img_w - 20)
            txt_y = np.clip(txt_y, 15, img_h - 5)
            cv2.putText(img, axis_labels[ax_i], (txt_x, txt_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, axis_colors[ax_i], 1, cv2.LINE_AA)
        
        # White dot at the origin
        ox = np.clip(origin[0], 0, img_w - 1)
        oy = np.clip(origin[1], 0, img_h - 1)
        cv2.circle(img, (ox, oy), 3, (255, 255, 255), -1)
        
        # Label
        lx = np.clip(origin[0] + 8, 0, img_w - 80)
        ly = np.clip(origin[1] - 12, 15, img_h - 5)

        # Background box behind the label for readability
        ts, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.rectangle(img, (lx - 2, ly - ts[1] - 2), (lx + ts[0] + 2, ly + 2), (0, 0, 0), -1)
        cv2.putText(img, label, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, label_color, 1, cv2.LINE_AA)

    def _draw_camera_frustum(self, img: np.ndarray, bird_view_params: tuple,
                            ego_camera_params: MujocoCameraParams) -> np.ndarray:
        """
        Draw the Ego camera frustum wireframe on the Birdview image to visualize
        the Ego camera field of view and orientation.

        How it works:
        1. Cast rays from the Ego camera position along its four frustum corner directions
        2. Project those 3D ray endpoints onto the Birdview camera image plane
        3. Connect them to outline the frustum

        Args:
            img: Birdview rendered image
            bird_view_params: Birdview camera projection parameters (cam_pos, cam_rot, K, flip_mat)
            ego_camera_params: Ego camera MuJoCo parameters (position, orientation, FOV, ...)

        Returns:
            The image with the frustum drawn
        """
        img_draw = img.copy()
        img_h, img_w = img_draw.shape[:2]
        bird_cam_pos, bird_cam_rot, bird_K, bird_flip = bird_view_params

        # ============================================================
        # 1. Get the Ego camera pose in the world frame
        # ============================================================
        model = self.twin_robot.model
        data_mj = self.twin_robot.data
        real_cam_name = self.twin_robot.camera_name
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, real_cam_name)

        ego_pos = data_mj.cam_xpos[cam_id].copy()           # camera position (world frame)
        ego_rot = data_mj.cam_xmat[cam_id].reshape(3, 3).copy()  # R_c2w (MuJoCo convention)

        # MuJoCo camera convention: -Z is the optical axis, X is right, -Y is up
        # Convert to the OpenCV convention: Z is forward, X is right, Y is down
        flip_yz = np.diag([1, -1, -1])
        
        # ============================================================
        # 2. Compute the four frustum corner ray directions (in the camera local frame)
        # ============================================================
        fovy_rad = np.deg2rad(ego_camera_params.fov)
        res_h, res_w = ego_camera_params.resolution  # (height, width)
        aspect = res_w / res_h
        
        half_h = np.tan(fovy_rad / 2.0)
        half_w = half_h * aspect
        
        # Normalized corner directions in the camera local frame (OpenCV convention)
        # Order: top-left, top-right, bottom-right, bottom-left
        corners_local_cv = np.array([
            [-half_w, -half_h, 1.0],  # top-left
            [ half_w, -half_h, 1.0],  # top-right
            [ half_w,  half_h, 1.0],  # bottom-right
            [-half_w,  half_h, 1.0],  # bottom-left
        ])

        # ============================================================
        # 3. Define the near and far plane corners of the frustum
        # ============================================================
        NEAR_DIST = 0.15   # near plane distance (meters)
        FAR_DIST = 1.5     # far plane distance (meters)

        def get_frustum_plane_points(distance):
            """Get the four corner points at a given distance (world frame)."""
            dirs_cv = corners_local_cv.copy()
            # Directions are normalized to z=1, so scale by the distance
            dirs_scaled = dirs_cv * distance  # the z component equals distance
            # To the MuJoCo local frame
            dirs_mj = (flip_yz @ dirs_scaled.T).T
            # To the world frame
            return (ego_rot @ dirs_mj.T).T + ego_pos
        
        near_pts = get_frustum_plane_points(NEAR_DIST)  # (4, 3)
        far_pts = get_frustum_plane_points(FAR_DIST)     # (4, 3)
        
        # ============================================================
        # 4. Project the 3D points onto the Birdview image
        # ============================================================
        def project_to_bird(pt_world):
            """Project a world point to Birdview image pixel coordinates."""
            p_cam = bird_cam_rot.T @ (pt_world - bird_cam_pos)
            p_cv = bird_flip @ p_cam
            if p_cv[2] <= 0.01:
                return None
            uv = bird_K @ p_cv
            u, v = int(uv[0] / uv[2]), int(uv[1] / uv[2])
            # Loose bounds, allowing points slightly outside the image (lines get clipped)
            margin = max(img_w, img_h)
            if abs(u) > margin * 3 or abs(v) > margin * 3:
                return None
            return (u, v)
        
        # Project all key points
        ego_px = project_to_bird(ego_pos)
        near_px = [project_to_bird(near_pts[i]) for i in range(4)]
        far_px = [project_to_bird(far_pts[i]) for i in range(4)]
        
        # ============================================================
        # 5. Draw the frustum
        # ============================================================
        FRUSTUM_COLOR = (0, 200, 200)      # cyan: frustum edges
        NEAR_PLANE_COLOR = (100, 255, 100) # light green: near plane
        FAR_PLANE_COLOR = (100, 100, 255)  # light red: far plane
        OPTICAL_AXIS_COLOR = (0, 255, 255) # yellow: optical axis

        # 5a. Draw the four edges from the camera origin to the far plane corners
        for i in range(4):
            if ego_px and far_px[i]:
                self._draw_dashed_line(img_draw, ego_px, far_px[i], 
                                    FRUSTUM_COLOR, 1, dash_length=6)
        
        # 5b. Draw the near plane rectangle (solid)
        for i in range(4):
            j = (i + 1) % 4
            if near_px[i] and near_px[j]:
                cv2.line(img_draw, near_px[i], near_px[j], 
                        NEAR_PLANE_COLOR, 1, cv2.LINE_AA)
        
        # 5c. Draw the far plane rectangle (dashed)
        for i in range(4):
            j = (i + 1) % 4
            if far_px[i] and far_px[j]:
                self._draw_dashed_line(img_draw, far_px[i], far_px[j], 
                                    FAR_PLANE_COLOR, 1, dash_length=5)
        
        # 5d. Draw the optical axis (center line pointing forward from the camera origin)
        optical_axis_end = ego_pos + ego_rot @ (flip_yz @ np.array([0, 0, FAR_DIST]))
        opt_px = project_to_bird(optical_axis_end)
        if ego_px and opt_px:
            cv2.arrowedLine(img_draw, ego_px, opt_px, 
                            OPTICAL_AXIS_COLOR, 1, tipLength=0.08)
        
        # 5e. Annotate the camera position
        if ego_px:
            cv2.circle(img_draw, ego_px, 5, (0, 255, 255), -1)
            # Label
            lx = ego_px[0] + 8
            ly = ego_px[1] - 8
            lx = np.clip(lx, 0, img_w - 60)
            ly = np.clip(ly, 15, img_h - 5)
            label = "EgoCam"
            ts, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
            cv2.rectangle(img_draw, (lx - 2, ly - ts[1] - 2), 
                        (lx + ts[0] + 2, ly + 2), (0, 0, 0), -1)
            cv2.putText(img_draw, label, (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)
        
        # 5f. Semi-transparent fill of the near plane (optional, improves readability)
        valid_near = [p for p in near_px if p is not None]
        if len(valid_near) == 4:
            overlay = img_draw.copy()
            pts_array = np.array(valid_near, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(overlay, [pts_array], NEAR_PLANE_COLOR)
            cv2.addWeighted(overlay, 0.15, img_draw, 0.85, 0, img_draw)
        
        return img_draw
