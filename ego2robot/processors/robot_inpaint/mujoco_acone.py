"""
MuJoCo twin robot for ACone dual-arm robot.

ACone is an integrated dual-arm robot (single base_link with two arms).
Unlike MujocoTwinBimanualRobot which composes two single-arm XMLs via
name-prefixing, this class loads the pre-built acone scene.xml directly.

Key differences from MujocoTwinBimanualRobot:
  - No XML composition / name prefixing
  - Joint names: left_joint1-8, right_joint11-18 (original names)
  - Fixed base (no robotN_mount bodies)
  - No cross-robot collision isolation needed (single model)

Convention: robot0 = right arm, robot1 = left arm (same as bimanual).
"""

import os
os.environ.setdefault("MUJOCO_GL", os.environ.get("PYOPENGL_PLATFORM", "osmesa"))
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import numpy as np
import mujoco
import mink
from mink import CollisionAvoidanceLimit, ConfigurationLimit
from collections import deque
from typing import Tuple, Dict, List, Optional, Any
from scipy.spatial.transform import Rotation
from loop_rate_limiters import RateLimiter

from ego2robot.processors.robot_inpaint.mujoco_twin_robot import (
    MujocoCameraParams,
    XML_PATH,
    GRIPPER_PHYSICAL_LIMITS,
    _ensure_gl_context,
)


class MujocoTwinACone:
    """Pure MuJoCo dual-arm robot twin for ACone."""

    IK_SOLVER = "quadprog"
    IK_MAX_ITERS = 200
    IK_POS_THRESHOLD = 1e-5
    IK_ORI_THRESHOLD = 1e-5
    IK_DAMPING = 1e-3
    IK_RATE_HZ = 500.0

    TASK_POSITION_COST = 10.0
    TASK_ORIENTATION_COST = 1.0
    TASK_LM_DAMPING = 1.0
    NI_ORIENTATION_COST = 0.01
    NI_POSTURE_COST = 1.0
    DEFAULT_POSTURE_COST = 1e-2

    ARM_SMOOTHING_ALPHA = 1.0

    # Pipeline coordinates are in left-armbase frame; MuJoCo model is in base_link frame.
    _LEFT_ARMBASE_OFFSET = np.array([0.08016067, 0.24943751, 0.11559218])

    # Joint name lists
    _LEFT_ARM_JOINTS = [f"left_joint{i}" for i in range(1, 7)]
    _LEFT_GRIPPER_JOINTS = ["left_joint7", "left_joint8"]
    _RIGHT_ARM_JOINTS = [f"right_joint{i}" for i in range(11, 17)]
    _RIGHT_GRIPPER_JOINTS = ["right_joint17", "right_joint18"]

    _GRIPPER_BODY_NAMES_LEFT = {"left_link7", "left_link8"}
    _GRIPPER_BODY_NAMES_RIGHT = {"right_link17", "right_link18"}

    _FINGERTIP_SITES = {
        'left_link7':   [0.069, -0.023, 0.006],
        'left_link8':   [0.069,  0.023, 0.006],
        'right_link17': [0.069, -0.023, 0.006],
        'right_link18': [0.069,  0.023, 0.006],
    }

    # Collision capsules: body_name -> (fromto_in_body_frame, radius)
    # fromto spans from body origin to approximate child-body position.
    _COLLISION_CAPSULES = {
        'left_link2':   ([0, 0, 0, -0.264, 0, 0], 0.05),
        'left_link3':   ([0, 0, 0, 0.245, 0, 0.056], 0.045),
        'left_link4':   ([0, 0, 0, 0.06775, 0, 0.0845], 0.04),
        'left_link5':   ([0, 0, 0, 0.02895, 0, -0.0845], 0.035),
        'left_link6':   ([0, 0, 0, 0.084, 0, -0.006], 0.035),
        'left_link7':   ([0, 0, 0, 0.044, 0, 0], 0.025),
        'right_link12': ([0, 0, 0, -0.264, 0, 0], 0.05),
        'right_link13': ([0, 0, 0, 0.245, 0, 0.056], 0.045),
        'right_link14': ([0, 0, 0, 0.06775, 0, 0.0845], 0.04),
        'right_link15': ([0, 0, 0, 0.02895, 0, -0.0845], 0.035),
        'right_link16': ([0, 0, 0, 0.084, 0, -0.006], 0.035),
        'right_link17': ([0, 0, 0, 0.044, 0, 0], 0.025),
    }
    _LEFT_COL_GEOMS = [f'{n}_col' for n in ['left_link2', 'left_link3', 'left_link4', 'left_link5', 'left_link6', 'left_link7']]
    _RIGHT_COL_GEOMS = [f'{n}_col' for n in ['right_link12', 'right_link13', 'right_link14', 'right_link15', 'right_link16', 'right_link17']]

    def __init__(
        self,
        camera_params: MujocoCameraParams,
        camera_height: int,
        camera_width: int,
        n_steps_short: int = 10,
        n_steps_long: int = 75,
        debug_cameras: Optional[List[str]] = None,
        square: bool = False,
        minimal_gripper_mask: bool = False,
        enable_cross_collision: bool = False,
        calibration: Optional[dict] = None,
    ):
        self.robot_name = "ACone"
        self.camera_params = camera_params
        self.camera_name = camera_params.name
        self.camera_height = camera_height
        self.camera_width = camera_width
        self.n_steps_short = n_steps_short
        self.n_steps_long = n_steps_long
        self.debug_cameras = list(debug_cameras) if debug_cameras else []
        self.square = square
        self.minimal_gripper_mask = minimal_gripper_mask
        self.enable_cross_collision = enable_cross_collision
        self.robot_base_pos = np.zeros(3)

        if calibration is not None and "left_armbase_offset" in calibration:
            self._LEFT_ARMBASE_OFFSET = calibration["left_armbase_offset"].copy()

        self.gripper_limits = GRIPPER_PHYSICAL_LIMITS["ACone"]
        self.arm_dof = 6

        # ── Load model via MjSpec ────────────────────────────
        xml_path = str(XML_PATH["ACone"])
        spec = mujoco.MjSpec.from_file(xml_path)
        spec.visual.global_.offwidth = max(camera_width, 1920)
        spec.visual.global_.offheight = max(camera_height, 1080)

        cam_spec = spec.worldbody.add_camera()
        cam_spec.name = camera_params.name
        cam_pos_world = np.asarray(camera_params.pos) + self._LEFT_ARMBASE_OFFSET
        cam_spec.pos = cam_pos_world.tolist()
        cam_spec.quat = camera_params.ori_wxyz.tolist()

        # ── Add camera collision sphere (prevents arms from passing in front of camera) ──
        cam_col_body = spec.worldbody.add_body()
        cam_col_body.name = "camera_collision"
        cam_col_body.pos = cam_pos_world.tolist()
        g_cam = cam_col_body.add_geom()
        g_cam.name = "camera_col"
        g_cam.type = mujoco.mjtGeom.mjGEOM_SPHERE
        g_cam.size = [0.05, 0, 0]
        g_cam.contype = 1
        g_cam.conaffinity = 1
        g_cam.group = 3
        g_cam.rgba = [0, 0, 1, 0.3]

        # ── Add collision capsule geoms ─────────────────────
        all_bodies = spec.worldbody.find_all(mujoco.mjtObj.mjOBJ_BODY)
        body_map = {b.name: b for b in all_bodies}
        for body_name, (fromto, radius) in self._COLLISION_CAPSULES.items():
            body = body_map.get(body_name)
            if body is None:
                continue
            g = body.add_geom()
            g.name = f'{body_name}_col'
            g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
            g.fromto = fromto
            g.size = [radius, 0, 0]
            g.contype = 1
            g.conaffinity = 1
            g.group = 3
            g.rgba = [1, 0, 0, 0.3]

        # ── Add fingertip sites ──────────────────────────────
        for body_name, tip_pos in self._FINGERTIP_SITES.items():
            body = body_map.get(body_name)
            if body is None:
                continue
            s = body.add_site()
            s.name = f'{body_name}_tip'
            s.pos = tip_pos
            s.size = [0.002, 0, 0]
            s.group = 4

        # ── Extend gripper joint range to allow closing past initial gap ──
        _gripper_jnames = {'left_joint7', 'left_joint8', 'right_joint17', 'right_joint18'}
        all_joints = spec.worldbody.find_all(mujoco.mjtObj.mjOBJ_JOINT)
        for j in all_joints:
            if j.name in _gripper_jnames:
                j.range = [-0.026, 0.044]

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

        # ── Gripper initial tip gap (accounting for fingertip offset in body frame) ───
        _b7 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_link7")
        _b8 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_link8")
        tip7_y = self.model.body_pos[_b7, 1] + self._FINGERTIP_SITES['left_link7'][1]
        tip8_y = self.model.body_pos[_b8, 1] + self._FINGERTIP_SITES['left_link8'][1]
        self._gripper_initial_gap = tip7_y - tip8_y

        # ── Find joint/site IDs ──────────────────────────────
        self._setup_ids()

        # ── IK setup (dual) ──────────────────────────────────
        self.configuration = mink.Configuration(self.model)

        self.ee_task_0 = mink.FrameTask(
            frame_name="attachment_site_right",
            frame_type="site",
            position_cost=self.TASK_POSITION_COST,
            orientation_cost=self.TASK_ORIENTATION_COST,
            lm_damping=self.TASK_LM_DAMPING,
        )
        self.ee_task_1 = mink.FrameTask(
            frame_name="attachment_site",
            frame_type="site",
            position_cost=self.TASK_POSITION_COST,
            orientation_cost=self.TASK_ORIENTATION_COST,
            lm_damping=self.TASK_LM_DAMPING,
        )
        self.posture_task = mink.PostureTask(model=self.model, cost=1e-2)
        self.tasks = [self.ee_task_0, self.ee_task_1, self.posture_task]

        # ── Collision avoidance limits ───────────────────────
        _all_arm_geoms = self._LEFT_COL_GEOMS + self._RIGHT_COL_GEOMS
        self.collision_limit = CollisionAvoidanceLimit(
            model=self.model,
            geom_pairs=[
                (self._LEFT_COL_GEOMS, self._RIGHT_COL_GEOMS),
                (_all_arm_geoms, ["camera_col"]),
            ],
            minimum_distance_from_collisions=0.03,
            collision_detection_distance=0.10,
        )
        self.config_limit = ConfigurationLimit(self.model)
        # DIAGNOSTIC: disable collision limits to isolate orientation error
        self.limits = [self.config_limit, self.collision_limit]

        # ── Rendering setup ──────────────────────────────────
        self._init_rendering(camera_params)

        print(f"[MujocoTwinACone] cam='{camera_params.name}' "
              f"res={camera_params.resolution} fov={camera_params.fov:.1f}° "
              f"fx={camera_params.focalpixel[0]:.1f} fy={camera_params.focalpixel[1]:.1f}")

        # ── Reset to home ────────────────────────────────────
        self._reset_to_home()

        # ── IK rate limiter ──────────────────────────────────
        self._rate = RateLimiter(frequency=self.IK_RATE_HZ, warn=False)

        # ── Orientation cost state (for NI↔non-NI smooth transition) ──
        self._ori_cost_0 = self.TASK_ORIENTATION_COST
        self._ori_cost_1 = self.TASK_ORIENTATION_COST

        # ── Observation history ──────────────────────────────
        self.obs_history: deque = deque()
        self.num_frames = 2

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup_ids(self):
        """Find joint/site/body IDs for ACone's left and right arms."""
        def _jid(name):
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)

        # EEF site IDs: robot0 = right, robot1 = left
        self._eef_site_0 = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site_right")
        self._eef_site_1 = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")

        # Arm joint IDs
        self._arm_joint_ids_0 = [_jid(n) for n in self._RIGHT_ARM_JOINTS]
        self._arm_joint_ids_1 = [_jid(n) for n in self._LEFT_ARM_JOINTS]
        self._gripper_joint_ids_0 = [_jid(n) for n in self._RIGHT_GRIPPER_JOINTS]
        self._gripper_joint_ids_1 = [_jid(n) for n in self._LEFT_GRIPPER_JOINTS]

        all_arm_ids = self._arm_joint_ids_0 + self._arm_joint_ids_1
        self._all_arm_joint_ids = np.array(all_arm_ids)

        self._arm_dof_ids_0 = [self.model.jnt_dofadr[j] for j in self._arm_joint_ids_0]
        self._arm_dof_ids_1 = [self.model.jnt_dofadr[j] for j in self._arm_joint_ids_1]

        # Map arm joint IDs to their actuator IDs
        self._arm_joint_to_actuator = {}
        for jid in all_arm_ids:
            for ai in range(self.model.nu):
                if (self.model.actuator_trntype[ai] == mujoco.mjtTrn.mjTRN_JOINT
                        and self.model.actuator_trnid[ai, 0] == jid):
                    self._arm_joint_to_actuator[jid] = ai
                    break

        # Gripper body IDs
        self._gripper_body_ids = set()
        self._gripper_body_ids_0 = set()
        self._gripper_body_ids_1 = set()
        for i in range(self.model.nbody):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            if not name:
                continue
            if name in self._GRIPPER_BODY_NAMES_RIGHT:
                self._gripper_body_ids.add(i)
                self._gripper_body_ids_0.add(i)
            elif name in self._GRIPPER_BODY_NAMES_LEFT:
                self._gripper_body_ids.add(i)
                self._gripper_body_ids_1.add(i)

        # End-effector region masks (gripper + 2 levels of parents)
        def _expand_to_parents(body_ids, n_levels=2):
            expanded = set(body_ids)
            frontier = set(body_ids)
            for _ in range(n_levels):
                parents = set()
                for bid in frontier:
                    pid = self.model.body_parentid[bid]
                    if pid > 0:
                        parents.add(pid)
                expanded |= parents
                frontier = parents
            return expanded

        self._end_body_ids_0 = _expand_to_parents(self._gripper_body_ids_0)
        self._end_body_ids_1 = _expand_to_parents(self._gripper_body_ids_1)

        # Per-geom ownership: 0=world, 1=right(robot0), 2=left(robot1)
        # base_link geoms are excluded (owner=0) — the real base is already
        # in the background video, so we must not render or mask it.
        self._geom_owner = np.zeros(self.model.ngeom, dtype=np.int8)
        base_link_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        for gi in range(self.model.ngeom):
            bid = self.model.geom_bodyid[gi]
            if bid == base_link_id:
                self.model.geom_group[gi] = 3  # hide from rendering
                continue
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname.startswith("right_link"):
                self._geom_owner[gi] = 1
            elif bname.startswith("left_link"):
                self._geom_owner[gi] = 2

    # ------------------------------------------------------------------
    # Rendering setup
    # ------------------------------------------------------------------

    def _init_rendering(self, camera_params: MujocoCameraParams):
        _ensure_gl_context()

        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._current_camera_params = camera_params

        self.scn = mujoco.MjvScene(self.model, maxgeom=10000)
        self.scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        self.scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = True

        extent = self.model.stat.extent
        if extent > 0:
            self.model.vis.map.znear = 0.01 / extent

        self.model.vis.global_.offwidth = max(self.camera_width, 1920)
        self.model.vis.global_.offheight = max(self.camera_height, 1080)

        self.ctx = mujoco.MjrContext(
            self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.viewport = mujoco.MjrRect(
            0, 0, self.camera_width, self.camera_height)

        self._render_cam = mujoco.MjvCamera()
        self._render_cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self._render_vopt = mujoco.MjvOption()
        for i in range(mujoco.mjNGROUP):
            self._render_vopt.geomgroup[i] = 1 if i <= 2 else 0
            self._render_vopt.sitegroup[i] = 0
        self._render_pert = mujoco.MjvPerturb()
        self._seg_scn = mujoco.MjvScene(self.model, maxgeom=10000)
        self._seg_scn.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = True
        self._seg_scn.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = True

        try:
            self._named_cam_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_params.name)
            if self._named_cam_id >= 0:
                cam_id = self._named_cam_id
                self.model.cam_pos[cam_id] = (
                    np.asarray(camera_params.pos) + self._LEFT_ARMBASE_OFFSET
                )
                self.model.cam_quat[cam_id] = camera_params.ori_wxyz
                self.model.cam_fovy[cam_id] = camera_params.fov
                self._apply_intrinsics(cam_id, camera_params)
        except Exception:
            self._named_cam_id = -1

    def _apply_intrinsics(self, cam_id: int, camera_params: MujocoCameraParams):
        fx, fy = camera_params.focalpixel
        img_h, img_w = camera_params.resolution
        if fx <= 0 or fy <= 0:
            return
        PIXEL_SIZE = 1e-5
        self.model.cam_sensorsize[cam_id] = [img_w * PIXEL_SIZE, img_h * PIXEL_SIZE]
        self.model.cam_intrinsic[cam_id] = [
            fx * PIXEL_SIZE, fy * PIXEL_SIZE,
            camera_params.principalpixel[0] * PIXEL_SIZE,
            camera_params.principalpixel[1] * PIXEL_SIZE,
        ]
        self.model.cam_resolution[cam_id] = [img_w, img_h]

    def _reset_to_home(self):
        try:
            key_id = self.model.key("home").id
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        except Exception:
            mujoco.mj_resetData(self.model, self.data)

        for i in range(self.model.njnt):
            if self.model.jnt_limited[i]:
                adr = self.model.jnt_qposadr[i]
                lo, hi = self.model.jnt_range[i]
                q = self.data.qpos[adr]
                if q < lo or q > hi:
                    self.data.qpos[adr] = (lo + hi) * 0.5

        mujoco.mj_forward(self.model, self.data)
        self.configuration.update(self.data.qpos)
        self.posture_task.set_target_from_configuration(self.configuration)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @staticmethod
    def _undo_processor_ori_mapping(ori_xyzw, is_left: bool) -> np.ndarray:
        """ACone site convention is Z=approach, Y=finger, X=cross — same as
        _get_robot_state assumes. No remapping needed."""
        return np.asarray(ori_xyzw)

    def move_to_target_state(
        self, state: dict, init: bool = False, render: bool = True
    ) -> Dict[str, Any]:
        """Move both arms to target states and optionally render.

        Args:
            state: {"pos": [right, left], "ori_xyzw": [right, left],
                    "gripper_pos": [right, left]}
        """
        pos_right = np.asarray(state["pos"][0]) + self._LEFT_ARMBASE_OFFSET
        pos_left = np.asarray(state["pos"][1]) + self._LEFT_ARMBASE_OFFSET
        ori_right = self._undo_processor_ori_mapping(state["ori_xyzw"][0], is_left=False)
        ori_left = self._undo_processor_ori_mapping(state["ori_xyzw"][1], is_left=True)
        grip_right = state["gripper_pos"][0]
        grip_left = state["gripper_pos"][1]

        self._set_ik_target(self.ee_task_0, pos_right, ori_right)
        self._set_ik_target(self.ee_task_1, pos_left, ori_left)

        ni_right = state.get("ni_right", False)
        ni_left = state.get("ni_left", False)
        target_cost_0 = self.NI_ORIENTATION_COST if ni_right else self.TASK_ORIENTATION_COST
        target_cost_1 = self.NI_ORIENTATION_COST if ni_left else self.TASK_ORIENTATION_COST
        alpha = 0.4
        if target_cost_0 >= self._ori_cost_0:
            self._ori_cost_0 = target_cost_0
        else:
            self._ori_cost_0 = self._ori_cost_0 * (1 - alpha) + target_cost_0 * alpha
        if target_cost_1 >= self._ori_cost_1:
            self._ori_cost_1 = target_cost_1
        else:
            self._ori_cost_1 = self._ori_cost_1 * (1 - alpha) + target_cost_1 * alpha
        self.ee_task_0.orientation_cost = self._ori_cost_0
        self.ee_task_1.orientation_cost = self._ori_cost_1

        self._solve_dual_ik(grip_right, grip_left, smooth=not init,
                            ni_right=ni_right, ni_left=ni_left)
        self._settle_contacts()

        if render:
            rgb, depth = self._render()
            robot_mask, gripper_mask, robot0_mask, robot1_mask, end0_mask, end1_mask = (
                self._render_segmentation_masks())
        else:
            rgb = depth = None
            robot_mask = gripper_mask = robot0_mask = robot1_mask = end0_mask = end1_mask = None

        actual_right = self.data.site_xpos[self._eef_site_0].copy()
        actual_left = self.data.site_xpos[self._eef_site_1].copy()
        right_raw_pos_err = float(np.linalg.norm(actual_right - pos_right))
        left_raw_pos_err = float(np.linalg.norm(actual_left - pos_left))

        right_mat = self.data.site_xmat[self._eef_site_0].reshape(3, 3)
        right_ori_err = float(
            (Rotation.from_matrix(right_mat).inv() * Rotation.from_quat(ori_right)).magnitude())
        left_mat = self.data.site_xmat[self._eef_site_1].reshape(3, 3)
        left_ori_err = float(
            (Rotation.from_matrix(left_mat).inv() * Rotation.from_quat(ori_left)).magnitude())

        # Use approach-direction error for validity (Z-axis of attachment_site).
        # Full orientation may be unreachable due to joint limits (e.g. joint14),
        # but approach direction is what matters for parallel grippers.
        target_right_mat = Rotation.from_quat(ori_right).as_matrix()
        right_approach_err = float(np.arccos(np.clip(
            np.dot(right_mat[:, 2], target_right_mat[:, 2]), -1.0, 1.0)))
        target_left_mat = Rotation.from_quat(ori_left).as_matrix()
        left_approach_err = float(np.arccos(np.clip(
            np.dot(left_mat[:, 2], target_left_mat[:, 2]), -1.0, 1.0)))

        ORI_ERROR_THRESHOLD = 0.05
        right_pos_err = right_raw_pos_err
        left_pos_err = left_raw_pos_err
        if right_approach_err > ORI_ERROR_THRESHOLD:
            right_pos_err = max(right_pos_err, right_approach_err)
        if left_approach_err > ORI_ERROR_THRESHOLD:
            left_pos_err = max(left_pos_err, left_approach_err)

        output: Dict[str, Any] = {
            "robot_mask": robot_mask,
            "gripper_mask": gripper_mask,
            "robot0_mask": robot0_mask,
            "robot1_mask": robot1_mask,
            "end0_mask": end0_mask,
            "end1_mask": end1_mask,
            "rgb_img": rgb,
            "depth_img": depth,
            "robot_pos": actual_right,
            "right_pos_err": right_pos_err,
            "left_pos_err": left_pos_err,
            "right_raw_pos_err": right_raw_pos_err,
            "left_raw_pos_err": left_raw_pos_err,
            "right_ori_err": right_ori_err,
            "left_ori_err": left_ori_err,
        }

        if render:
            for cam in self.debug_cameras:
                output[f"{cam}_img"] = self._render_debug_camera(cam)

        return output

    def update_camera(self, camera_params: MujocoCameraParams) -> None:
        if self._named_cam_id >= 0:
            self.model.cam_pos[self._named_cam_id] = np.asarray(camera_params.pos) + self._LEFT_ARMBASE_OFFSET
            self.model.cam_quat[self._named_cam_id] = camera_params.ori_wxyz
            self.model.cam_fovy[self._named_cam_id] = camera_params.fov
            self._apply_intrinsics(self._named_cam_id, camera_params)
        self._current_camera_params = camera_params

    def get_observations(self) -> Dict[str, np.ndarray]:
        def _get_eef_obs(site_id, joint_ids, gripper_ids, prefix):
            eef_pos = self.data.site_xpos[site_id].copy()
            eef_mat = self.data.site_xmat[site_id].reshape(3, 3).copy()
            eef_quat = Rotation.from_matrix(eef_mat).as_quat(scalar_first=False)
            joint_pos = np.array([self.data.qpos[self.model.jnt_qposadr[j]]
                                  for j in joint_ids])
            gripper_qpos = np.array([self.data.qpos[self.model.jnt_qposadr[j]]
                                     for j in gripper_ids])
            return {
                f"{prefix}_eef_pos": eef_pos,
                f"{prefix}_eef_quat": eef_quat,
                f"{prefix}_joint_pos": joint_pos,
                f"{prefix}_gripper_qpos": gripper_qpos,
            }

        obs = {}
        obs.update(_get_eef_obs(
            self._eef_site_0, self._arm_joint_ids_0,
            self._gripper_joint_ids_0, "robot0"))
        obs.update(_get_eef_obs(
            self._eef_site_1, self._arm_joint_ids_1,
            self._gripper_joint_ids_1, "robot1"))
        return obs

    def detect_cross_contacts(self) -> int:
        """Count contacts between left and right arm geoms."""
        right_geoms = set()
        left_geoms = set()
        for gi in range(self.model.ngeom):
            if self._geom_owner[gi] == 1:
                right_geoms.add(gi)
            elif self._geom_owner[gi] == 2:
                left_geoms.add(gi)

        count = 0
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            g1, g2 = c.geom1, c.geom2
            if ((g1 in right_geoms and g2 in left_geoms) or
                    (g1 in left_geoms and g2 in right_geoms)):
                count += 1
        return count

    def close(self):
        if hasattr(self, 'ctx') and self.ctx is not None:
            try:
                self.ctx.free()
            except Exception:
                pass
            self.ctx = None

    def reset(self):
        self._reset_to_home()
        self.obs_history = deque()
        self._prev_arm_qpos = None

    # ------------------------------------------------------------------
    # IK solving
    # ------------------------------------------------------------------

    def _set_ik_target(self, task: mink.FrameTask, pos: np.ndarray, ori_xyzw: np.ndarray):
        quat_wxyz = np.array([ori_xyzw[3], ori_xyzw[0], ori_xyzw[1], ori_xyzw[2]])
        rotation = mink.SO3(wxyz=quat_wxyz)
        T_wt = mink.SE3.from_rotation_and_translation(rotation, pos)
        task.set_target(T_wt)

    def _solve_dual_ik(self, grip_right: float, grip_left: float, smooth: bool = True,
                       ni_right: bool = False, ni_left: bool = False):
        self.posture_task.set_target_from_configuration(self.configuration)
        if ni_right or ni_left:
            cost_vec = np.full(self.model.nv, self.DEFAULT_POSTURE_COST)
            if ni_right:
                for d in self._arm_dof_ids_0:
                    cost_vec[d] = self.NI_POSTURE_COST
            if ni_left:
                for d in self._arm_dof_ids_1:
                    cost_vec[d] = self.NI_POSTURE_COST
            self.posture_task.set_cost(cost_vec)
        else:
            self.posture_task.set_cost(self.DEFAULT_POSTURE_COST)

        for _ in range(self.IK_MAX_ITERS):
            vel = mink.solve_ik(
                self.configuration, self.tasks,
                self._rate.dt, self.IK_SOLVER, self.IK_DAMPING,
                limits=self.limits,
            )
            self.configuration.integrate_inplace(vel, self._rate.dt)

            err_0 = self.ee_task_0.compute_error(self.configuration)
            err_1 = self.ee_task_1.compute_error(self.configuration)
            converged_0 = (np.linalg.norm(err_0[:3]) <= self.IK_POS_THRESHOLD
                           and np.linalg.norm(err_0[3:]) <= self.IK_ORI_THRESHOLD)
            converged_1 = (np.linalg.norm(err_1[:3]) <= self.IK_POS_THRESHOLD
                           and np.linalg.norm(err_1[3:]) <= self.IK_ORI_THRESHOLD)
            if converged_0 and converged_1:
                break

        arm_ids = self._all_arm_joint_ids
        raw_qpos = self.configuration.q[arm_ids].copy()
        self._prev_arm_qpos = raw_qpos.copy()
        self.data.qpos[arm_ids] = raw_qpos

        # Set grippers kinematically (half_width for both arms)
        self._set_gripper(grip_right, robot_idx=0)
        self._set_gripper(grip_left, robot_idx=1)

    def _set_gripper(self, gripper_width: float, robot_idx: int):
        """Set gripper using half_width kinematic map."""
        min_w, max_w = self.gripper_limits
        gripper_width = np.clip(gripper_width, min_w, max_w)
        half = (gripper_width - self._gripper_initial_gap) / 2.0

        if robot_idx == 0:
            joint_names = self._RIGHT_GRIPPER_JOINTS
        else:
            joint_names = self._LEFT_GRIPPER_JOINTS

        for jname in joint_names:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                adr = self.model.jnt_qposadr[jid]
                self.data.qpos[adr] = half

    def _settle_contacts(self):
        mujoco.mj_forward(self.model, self.data)
        self.configuration.update(self.data.qpos)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render(self) -> Tuple[np.ndarray, np.ndarray]:
        rgb = np.zeros((self.camera_height, self.camera_width, 3), dtype=np.uint8)
        depth = np.zeros((self.camera_height, self.camera_width), dtype=np.float32)

        if self._named_cam_id >= 0:
            self._render_cam.fixedcamid = self._named_cam_id
            cam = self._render_cam
        else:
            cam = self.cam

        mujoco.mjv_updateScene(
            self.model, self.data,
            self._render_vopt, self._render_pert,
            cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        mujoco.mjr_render(self.viewport, self.scn, self.ctx)
        mujoco.mjr_readPixels(rgb, depth, self.viewport, self.ctx)

        rgb = np.flipud(rgb)
        depth = np.flipud(depth)

        extent = float(self.model.stat.extent)
        near = float(self.model.vis.map.znear) * extent
        far = float(self.model.vis.map.zfar) * extent
        denom = far - depth * (far - near)
        denom = np.where(np.abs(denom) < 1e-10, 1e-10, denom)
        depth_linear = near * far / denom

        rgb_float = rgb.astype(np.float64) / 255.0
        return rgb_float, depth_linear

    def _render_segmentation_masks(self):
        if self._named_cam_id >= 0:
            self._render_cam.fixedcamid = self._named_cam_id
            cam = self._render_cam
        else:
            cam = self.cam

        mujoco.mjv_updateScene(
            self.model, self.data,
            self._render_vopt, self._render_pert,
            cam, mujoco.mjtCatBit.mjCAT_ALL, self._seg_scn)
        mujoco.mjr_render(self.viewport, self._seg_scn, self.ctx)

        seg_rgb = np.zeros((self.camera_height, self.camera_width, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(seg_rgb, None, self.viewport, self.ctx)
        seg_rgb = np.flipud(seg_rgb)

        seg_ids = (
            seg_rgb[:, :, 0].astype(np.int32)
            + seg_rgb[:, :, 1].astype(np.int32) * 256
            + seg_rgb[:, :, 2].astype(np.int32) * 65536
            - 1
        )

        scene_to_model = {}
        for si in range(self._seg_scn.ngeom):
            scene_to_model[si] = self._seg_scn.geoms[si].objid

        robot_mask = np.zeros((self.camera_height, self.camera_width), dtype=np.uint8)
        gripper_mask = np.zeros((self.camera_height, self.camera_width), dtype=np.uint8)
        robot0_mask = np.zeros((self.camera_height, self.camera_width), dtype=np.uint8)
        robot1_mask = np.zeros((self.camera_height, self.camera_width), dtype=np.uint8)
        end0_mask = np.zeros((self.camera_height, self.camera_width), dtype=np.uint8)
        end1_mask = np.zeros((self.camera_height, self.camera_width), dtype=np.uint8)

        for scene_idx in np.unique(seg_ids):
            if scene_idx < 0 or scene_idx >= self._seg_scn.ngeom:
                continue
            geom_id = scene_to_model.get(scene_idx, -1)
            if geom_id < 0 or geom_id >= self.model.ngeom:
                continue
            body_id = self.model.geom_bodyid[geom_id]
            if body_id == 0:
                continue

            pixel_mask = seg_ids == scene_idx

            if body_id in self._gripper_body_ids:
                gripper_mask[pixel_mask] = 1
            else:
                robot_mask[pixel_mask] = 1

            if body_id in self._end_body_ids_0:
                end0_mask[pixel_mask] = 1
            if body_id in self._end_body_ids_1:
                end1_mask[pixel_mask] = 1

            owner = self._geom_owner[geom_id]
            if owner == 1:
                robot0_mask[pixel_mask] = 1
            elif owner == 2:
                robot1_mask[pixel_mask] = 1

        return robot_mask, gripper_mask, robot0_mask, robot1_mask, end0_mask, end1_mask

    def _render_debug_camera(self, camera_name: str) -> np.ndarray:
        try:
            cam_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        except Exception:
            return np.zeros((self.camera_height, self.camera_width, 3), dtype=np.float64)

        if cam_id < 0:
            return np.zeros((self.camera_height, self.camera_width, 3), dtype=np.float64)

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = cam_id

        rgb = np.zeros((self.camera_height, self.camera_width, 3), dtype=np.uint8)
        mujoco.mjv_updateScene(
            self.model, self.data,
            mujoco.MjvOption(), mujoco.MjvPerturb(),
            cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        mujoco.mjr_render(self.viewport, self.scn, self.ctx)
        mujoco.mjr_readPixels(rgb, None, self.viewport, self.ctx)
        rgb = np.flipud(rgb)
        return rgb.astype(np.float64) / 255.0

    def render_arbitrary(self, width: int, height: int,
                         camera_name: str = None, camera_id: int = -1) -> np.ndarray:
        if camera_name is not None:
            camera_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if camera_id < 0:
            return np.zeros((height, width, 3), dtype=np.uint8)

        # Temporarily show collision geoms (group 3→0), but skip base_link
        # geoms — the camera sits inside the base_link mesh.
        base_link_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        hidden_geoms = []
        for gi in range(self.model.ngeom):
            if self.model.geom_group[gi] == 3 and self.model.geom_bodyid[gi] != base_link_id:
                hidden_geoms.append(gi)
                self.model.geom_group[gi] = 0

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = camera_id

        vp = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjv_updateScene(
            self.model, self.data,
            mujoco.MjvOption(), mujoco.MjvPerturb(),
            cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        mujoco.mjr_render(vp, self.scn, self.ctx)

        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        depth = np.zeros((height, width), dtype=np.float32)
        mujoco.mjr_readPixels(rgb, depth, vp, self.ctx)
        rgb = np.flipud(rgb)
        depth = np.flipud(depth)

        # Restore hidden geoms
        for gi in hidden_geoms:
            self.model.geom_group[gi] = 3

        # Replace dark background with light gray-blue
        bg_mask = depth >= 0.9999
        rgb[bg_mask] = [215, 225, 235]

        return rgb

    def render_topview(self, width: int = 640, height: int = 480) -> np.ndarray:
        """Render from directly above with green background."""
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.3, 0.0, 0.0]
        cam.distance = 1.2
        cam.azimuth = 90
        cam.elevation = -90

        opt = mujoco.MjvOption()
        opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]

        vp = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjv_updateScene(
            self.model, self.data, opt, mujoco.MjvPerturb(),
            cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        mujoco.mjr_render(vp, self.scn, self.ctx)

        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(rgb, None, vp, self.ctx)
        rgb = np.flipud(rgb)

        dark = rgb.sum(axis=2) <= 25
        rgb[dark] = [0, 200, 0]

        return rgb
