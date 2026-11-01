"""
Pure MuJoCo single-arm robot twin (no robosuite dependency).

Uses mujoco + mink for IK solving and MuJoCo native rendering.
Drop-in replacement for TwinRobot with identical output interface.

Reference: oxe-auge/AugE-Toolkit/core/RobotReplay.py
"""

import os
import atexit
import ctypes

os.environ.setdefault("MUJOCO_GL", os.environ.get("PYOPENGL_PLATFORM", "osmesa"))
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import pathlib
import numpy as np
import mujoco
import mink
from collections import deque
from dataclasses import dataclass
from typing import Tuple, Dict, List, Optional, Any
from scipy.spatial.transform import Rotation
from loop_rate_limiters import RateLimiter


# ============================================================
# EGL context management (mirrors robosuite/renderers/context/egl_context.py)
# MuJoCo needs an active OpenGL context before MjrContext can be created.
# ============================================================

_EGL_DISPLAY = None   # module-level singleton


_GL_CONTEXT = None  # holds either EGL display or OSMesa context


def _ensure_gl_context(device_id: int = 0):
    """Ensure a headless GL context exists (once per process).

    Supports both EGL (GPU) and OSMesa (CPU) backends based on MUJOCO_GL.
    """
    global _GL_CONTEXT

    if _GL_CONTEXT is not None:
        return  # already initialised

    gl_backend = os.environ.get("MUJOCO_GL", "osmesa").lower()

    if gl_backend == "osmesa":
        # OSMesa software rendering — create context via mujoco helper
        from mujoco import GLContext
        _GL_CONTEXT = GLContext(max_width=1920, max_height=1080)
        _GL_CONTEXT.make_current()
        return

    try:
        from mujoco.egl import egl_ext as EGL
    except ImportError:
        raise RuntimeError(
            "mujoco.egl is not available. Make sure the mujoco package was installed "
            "with EGL support and that libEGL is present on the system."
        )

    # --- pick device ---
    all_devices = EGL.eglQueryDevicesEXT()
    selected = os.environ.get(
        "MUJOCO_EGL_DEVICE_ID",
        os.environ.get("CUDA_VISIBLE_DEVICES", None),
    )
    if selected is None:
        dev_idx = max(device_id, 0)
    elif selected.isdigit():
        dev_idx = int(selected)
    else:
        parts = [int(x) for x in selected.split(",")]
        dev_idx = parts[0] if device_id < 0 else device_id

    if dev_idx >= len(all_devices):
        dev_idx = 0

    # --- init display ---
    display = EGL.eglGetPlatformDisplayEXT(
        EGL.EGL_PLATFORM_DEVICE_EXT, all_devices[dev_idx], None
    )
    if display == EGL.EGL_NO_DISPLAY:
        raise RuntimeError("EGL: eglGetPlatformDisplayEXT returned EGL_NO_DISPLAY")
    EGL.eglInitialize(display, None, None)
    _EGL_DISPLAY = display
    atexit.register(EGL.eglTerminate, _EGL_DISPLAY)

    # --- choose config ---
    attrs = (
        EGL.EGL_RED_SIZE, 8,
        EGL.EGL_GREEN_SIZE, 8,
        EGL.EGL_BLUE_SIZE, 8,
        EGL.EGL_ALPHA_SIZE, 8,
        EGL.EGL_DEPTH_SIZE, 24,
        EGL.EGL_STENCIL_SIZE, 8,
        EGL.EGL_COLOR_BUFFER_TYPE, EGL.EGL_RGB_BUFFER,
        EGL.EGL_SURFACE_TYPE, EGL.EGL_PBUFFER_BIT,
        EGL.EGL_RENDERABLE_TYPE, EGL.EGL_OPENGL_BIT,
        EGL.EGL_NONE,
    )
    config = EGL.EGLConfig()
    num_configs = ctypes.c_long()
    EGL.eglChooseConfig(_EGL_DISPLAY, attrs, ctypes.byref(config), 1, num_configs)
    if num_configs.value < 1:
        raise RuntimeError("EGL: no matching framebuffer config found")

    EGL.eglBindAPI(EGL.EGL_OPENGL_API)
    ctx = EGL.eglCreateContext(_EGL_DISPLAY, config, EGL.EGL_NO_CONTEXT, None)
    if not ctx:
        raise RuntimeError("EGL: eglCreateContext failed")

    if not EGL.eglMakeCurrent(_EGL_DISPLAY, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, ctx):
        raise RuntimeError("EGL: eglMakeCurrent failed")


# ============================================================
# Data classes
# ============================================================

@dataclass
class MujocoCameraParams:
    """Camera parameters for MuJoCo simulation."""
    name: str
    pos: np.ndarray
    ori_wxyz: np.ndarray
    fov: float
    resolution: Tuple[int, int]
    sensorsize: np.ndarray
    principalpixel: np.ndarray
    focalpixel: np.ndarray


# ============================================================
# Constants
# ============================================================

_ROOT = pathlib.Path(__file__).resolve().parent
_ROBOT_XML_ROOT = _ROOT.parent.parent / "robot" / "xml"

# ACone scene path.
_ACONE_SCENE_XML = os.environ.get(
    "ACONE_SCENE_XML", str(_ROBOT_XML_ROOT / "acone/scene.xml")
)

# Robot name → scene.xml path
XML_PATH = {
    "Panda":   _ROBOT_XML_ROOT / "panda/scene.xml",
    "Kinova3": _ROBOT_XML_ROOT / "kinova3/scene.xml",
    "Jaco":    _ROBOT_XML_ROOT / "jaco/scene.xml",
    "IIWA":    _ROBOT_XML_ROOT / "kuka_iiwa/scene.xml",
    "UR5e":    _ROBOT_XML_ROOT / "universal_robots_ur5e/scene.xml",
    "Sawyer":  _ROBOT_XML_ROOT / "sawyer/scene.xml",
    "FR3":       _ROBOT_XML_ROOT / "franka_fr3/scene.xml",
    "xArm7":     _ROBOT_XML_ROOT / "ufactory_xarm7/scene.xml",
    "UR10e":     _ROBOT_XML_ROOT / "universal_robots_ur10e/scene.xml",
    "ViperX":    _ROBOT_XML_ROOT / "trossen_vx300s/scene.xml",
    "WidowX":    _ROBOT_XML_ROOT / "trossen_wx250s/scene.xml",
    "ARXL5":     _ROBOT_XML_ROOT / "arx_l5/scene.xml",
    "Piper":     _ROBOT_XML_ROOT / "agilex_piper/scene.xml",
    "SOArm100":  _ROBOT_XML_ROOT / "trs_so_arm100/scene.xml",
    "YAM":       _ROBOT_XML_ROOT / "i2rt_yam/scene.xml",
    "AlohaAgilex": _ROBOT_XML_ROOT / "aloha_agilex/scene.xml",
    "ACone":       pathlib.Path(_ACONE_SCENE_XML),
}

# Joint IDs for gripper joints (to exclude from IK arm control)
GRIPPER_JOINT_IDS = {
    "Panda":   list(range(7, 9)),
    "Kinova3": list(range(7, 13)),
    "Jaco":    list(range(6, 12)),
    "IIWA":    list(range(7, 13)),
    "UR5e":    list(range(6, 14)),
    "Sawyer":  list(range(7, 9)),
    "FR3":       list(range(7, 9)),       # finger_joint1, finger_joint2
    "xArm7":     list(range(7, 13)),      # 6 gripper joints (driver, finger, inner_knuckle x2)
    "UR10e":     list(range(6, 14)),      # 8 Robotiq joints (same as UR5e)
    "ViperX":    list(range(6, 8)),       # left_finger, right_finger
    "WidowX":    list(range(6, 8)),       # left_finger, right_finger
    "ARXL5":     list(range(6, 8)),       # joint7, joint8
    "Piper":     list(range(6, 8)),       # joint7, joint8
    "SOArm100":  [5],                     # Jaw (single rotary joint)
    "YAM":       list(range(6, 8)),       # left_finger, right_finger
    "AlohaAgilex": list(range(6, 8)),     # joint7, joint8
    "ACone":       list(range(6, 8)),     # left_joint7, left_joint8 (dual-arm handled in mujoco_acone.py)
}

# Gripper actuator configuration
GRIPPER_RANGES = {
    "Panda":   {"open": 255, "close": 0,    "actuators": ["actuator8"]},
    "Kinova3": {"open": 0,   "close": 0.82, "actuators": ["fingers_actuator"]},
    "Jaco":    {"open": 1.3, "close": 0.5,  "actuators": ["joint_thumb_motor", "joint_index_motor", "joint_pinky_motor"]},
    "IIWA":    {"open": 0,   "close": 0.82, "actuators": ["fingers_actuator"]},
    "UR5e":    {"open": 0.0, "close": 1.0,  "actuators": ["fingers_actuator"]},
    "Sawyer":  {"open": -0.0115, "close": 0.020833, "actuators": ["gripper_r_finger_joint", "gripper_l_finger_joint"],
                "flip": ["gripper_l_finger_joint"]},
    "FR3":       {"open": 255, "close": 0,      "actuators": ["actuator8"]},
    "xArm7":     {"open": 0,   "close": 255,    "actuators": ["gripper"]},
    "UR10e":     {"open": 0.0, "close": 1.0,    "actuators": ["fingers_actuator"]},
    "ViperX":    {"open": 0.057, "close": 0.021, "actuators": ["gripper"]},
    "WidowX":    {"open": 0.037, "close": 0.015, "actuators": ["gripper"]},
    "ARXL5":     {"open": 0.044, "close": 0.0,  "actuators": ["gripper"]},
    "Piper":     {"open": 0.035, "close": 0.0,  "actuators": ["gripper"]},
    "SOArm100":  {"open": 1.75,  "close": -0.174, "actuators": ["Jaw"]},
    "YAM":       {"open": 0.037524, "close": 0.0,  "actuators": ["gripper"]},
    "AlohaAgilex": {"open": 0.04765, "close": 0.0, "actuators": ["gripper"]},
    "ACone":       {"open": 0.044, "close": 0.0, "actuators": ["left_gripper"]},
}

# Physical gripper width limits (meters)  ── for width → action mapping
GRIPPER_PHYSICAL_LIMITS = {
    "Panda":   (0.0, 0.080),
    "Kinova3": (0.0, 0.085),
    "Jaco":    (0.0, 0.125),
    "IIWA":    (0.0, 0.085),
    "UR5e":    (0.0, 0.085),
    "Sawyer":  (0.0141, 0.0788),
    "FR3":       (0.0, 0.080),
    "xArm7":     (0.0, 0.085),
    "UR10e":     (0.0, 0.085),
    "ViperX":    (0.015, 0.087),
    "WidowX":    (0.011, 0.055),
    "ARXL5":     (0.0, 0.088),
    "Piper":     (0.0, 0.070),
    "SOArm100":  (0.0, 0.050),
    "YAM":       (0.004, 0.075),
    "AlohaAgilex": (0.007, 0.102),
    "ACone":       (0.0, 0.088),
}

# Robots listed here map hand_dist in [input_min, input_max] to gripper width in
# [physical_min, physical_max].  Robots not listed use 1:1 physical mapping with
# the hand distance clipped to GRIPPER_PHYSICAL_LIMITS.
GRIPPER_INPUT_RANGE: dict = {}

# Kinematic gripper joint mapping ── how to set qpos directly from gripper_width
# Each entry maps robot_name → list of (joint_name, formula_type, params)
#   formula_type:
#     "half_width"   → qpos = gripper_width / 2
#     "neg_half_width" → qpos = -(gripper_width / 2)
#     "interp"       → qpos = np.interp(gripper_width, [min_w, max_w], [close_val, open_val])
#                       where close_val/open_val are the actuator ctrl values = target qpos
#     "neg_interp"   → qpos = -np.interp(...)
#
# Robots NOT listed here fall back to physics-based settling (complex linkage grippers).
GRIPPER_KINEMATIC_MAP = {
    # ── Tendon-based parallel: finger_joint1 = finger_joint2 = width/2 ──
    "Panda":     [("finger_joint1", "half_width"), ("finger_joint2", "half_width")],
    "FR3":       [("finger_joint1", "half_width"), ("finger_joint2", "half_width")],
    # ── Position actuator on joint + mirror equality (polycoef "0 -1 0 0 0") ──
    "ViperX":    [("left_finger", "interp"),  ("right_finger", "neg_interp")],
    "WidowX":    [("left_finger", "interp"),  ("right_finger", "neg_interp")],
    "ARXL5":     [("joint7", "interp"),       ("joint8", "neg_interp")],
    "Piper":     [("joint7", "interp"),       ("joint8", "neg_interp")],
    "YAM":       [("left_finger", "interp"),  ("right_finger", "neg_interp")],
    # ── Independent position actuators (no coupling) ──
    "Sawyer":    [("r_finger_joint", "interp"), ("l_finger_joint", "neg_interp")],
    "SOArm100":  [("Jaw", "interp")],
    # ── Motor actuator + mirror equality ──
    "AlohaAgilex": [("joint7", "interp"), ("joint8", "neg_interp")],
    "ACone": [("left_joint7", "half_width"), ("left_joint8", "half_width")],
}

# Calibration lookup tables: ctrl_value → joint qpos.
# Used by _set_gripper to set all gripper joints kinematically without physics
# steps.  Robots absent from the table fall back to GRIPPER_KINEMATIC_MAP.
from ego2robot.processors.calibration_ctrl import GRIPPER_CALIBRATION

# Number of arm DOFs per robot
ARM_DOF = {
    "Panda": 7, "Kinova3": 7, "Jaco": 6,
    "IIWA": 7, "UR5e": 6, "Sawyer": 7,
    "FR3": 7, "xArm7": 7,
    "UR10e": 6, "ViperX": 6, "WidowX": 6,
    "ARXL5": 6, "Piper": 6,
    "SOArm100": 5, "YAM": 6,
    "AlohaAgilex": 6,
    "ACone": 6,
}


# ============================================================
# MujocoTwinRobot
# ============================================================

class MujocoTwinRobot:
    """
    Pure MuJoCo single-arm robot twin.

    Drop-in replacement for the robosuite-based TwinRobot. Provides the same
    output dictionary from ``move_to_target_state`` so that
    ``RobotInpaintProcessor`` can be used unchanged.
    """

    # IK defaults (same as oxe-auge)
    IK_SOLVER = "quadprog"
    IK_MAX_ITERS = 100
    IK_POS_THRESHOLD = 1e-5
    IK_ORI_THRESHOLD = 1e-5
    IK_DAMPING = 1e-3
    IK_RATE_HZ = 500.0

    TASK_POSITION_COST = 10.0
    TASK_ORIENTATION_COST = 2.0
    TASK_LM_DAMPING = 1.0

    GRIPPER_SETTLE_STEPS = 50  # physics steps for linkage grippers only

    # Temporal smoothing: EMA blending factor for arm joint positions.
    # 1.0 = no smoothing (raw IK), 0.0 = frozen.  0.7 is a mild default.
    ARM_SMOOTHING_ALPHA = 1.0

    def __init__(
        self,
        robot_name: str,
        camera_params: MujocoCameraParams,
        camera_height: int,
        camera_width: int,
        n_steps_short: int = 3,
        n_steps_long: int = 75,
        debug_cameras: Optional[List[str]] = None,
        square: bool = False,
        robot_base_pos: Optional[np.ndarray] = None,
        minimal_gripper_mask: bool = False,
    ):
        self.robot_name = robot_name
        self.camera_params = camera_params
        self.camera_name = camera_params.name
        self.minimal_gripper_mask = minimal_gripper_mask
        self.camera_height = camera_height
        self.camera_width = camera_width
        self.n_steps_short = n_steps_short
        self.n_steps_long = n_steps_long
        self.debug_cameras = list(debug_cameras) if debug_cameras else []
        self.square = square
        self.robot_base_pos = robot_base_pos if robot_base_pos is not None else np.zeros(3)

        self.gripper_config = GRIPPER_RANGES[robot_name]
        self.gripper_limits = GRIPPER_PHYSICAL_LIMITS[robot_name]
        self.arm_dof = ARM_DOF[robot_name]
        self.gripper_joint_ids = GRIPPER_JOINT_IDS[robot_name]

        # ── Load model ──────────────────────────────────────
        xml_path = str(XML_PATH[robot_name])
        # Use MjSpec to add a named camera before compiling the model.
        # The robot XMLs don't include cameras, but we need one to apply
        # intrinsics (sensorsize/cam_intrinsic) via the MuJoCo camera model.
        spec = mujoco.MjSpec.from_file(xml_path)
        cam_spec = spec.worldbody.add_camera()
        cam_spec.name = camera_params.name
        cam_spec.pos = camera_params.pos.tolist()
        cam_spec.quat = camera_params.ori_wxyz.tolist()
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

        # ── IK setup (mink) ─────────────────────────────────
        self.configuration = mink.Configuration(self.model)
        self.end_effector_task = mink.FrameTask(
            frame_name="attachment_site",
            frame_type="site",
            position_cost=self.TASK_POSITION_COST,
            orientation_cost=self.TASK_ORIENTATION_COST,
            lm_damping=self.TASK_LM_DAMPING,
        )
        self.posture_task = mink.PostureTask(model=self.model, cost=1e-2)
        self.tasks = [self.end_effector_task, self.posture_task]

        # ── Rendering setup ─────────────────────────────────
        self._init_rendering(camera_params)

        print(f"[MujocoTwinRobot] {robot_name} | cam='{camera_params.name}' "
              f"res={camera_params.resolution} fov={camera_params.fov:.1f}° "
              f"fx={camera_params.focalpixel[0]:.1f} fy={camera_params.focalpixel[1]:.1f} "
              f"pp=({camera_params.principalpixel[0]:.1f}, {camera_params.principalpixel[1]:.1f})")

        # ── Reset to home keyframe ──────────────────────────
        self._reset_to_home()

        # ── Cache site id for EEF ───────────────────────────
        self._eef_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site"
        )

        # ── IK rate limiter ─────────────────────────────────
        self._rate = RateLimiter(frequency=self.IK_RATE_HZ, warn=False)

        # ── Arm joint IDs (non-gripper) ─────────────────────
        self._arm_joint_ids = [
            j for j in range(self.model.njnt)
            if j not in self.gripper_joint_ids
        ]

        # ── Map arm joint IDs to their actuator IDs (for ctrl pinning) ──
        self._arm_joint_to_actuator = {}
        for jid in self._arm_joint_ids:
            for ai in range(self.model.nu):
                if (self.model.actuator_trntype[ai] == mujoco.mjtTrn.mjTRN_JOINT
                        and self.model.actuator_trnid[ai, 0] == jid):
                    self._arm_joint_to_actuator[jid] = ai
                    break

        # ── Observation history ─────────────────────────────
        self.obs_history: deque = deque()
        self.num_frames = 2

        # ── Identify gripper body IDs for segmentation ──────
        self._gripper_body_ids = self._find_gripper_body_ids()

        # ── Cache gripper calibration lookup table ──
        # Resolves joint names → qpos addresses once at init; _set_gripper
        # then does np.interp per joint — no physics steps needed.
        cal = GRIPPER_CALIBRATION.get(self.robot_name)
        if cal is not None:
            ctrl_arr = np.asarray(cal["ctrl_values"], dtype=np.float64)
            qpos_arrs = []
            adr_list = []
            for j, jname in enumerate(cal["joint_names"]):
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                if jid < 0:
                    continue
                adr_list.append(self.model.jnt_qposadr[jid])
                qpos_arrs.append(np.asarray(cal["qpos"][j], dtype=np.float64))
            self._gripper_cal_cache = {
                "ctrl": ctrl_arr,
                "adrs": adr_list,
                "qpos": qpos_arrs,
            }
        else:
            self._gripper_cal_cache = None

        # Temporal smoothing state (initialised on first frame)
        self._prev_arm_qpos = None

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _init_rendering(self, camera_params: MujocoCameraParams):
        """Set up MuJoCo offscreen rendering components."""
        # Must have an active GL context before creating MjrContext
        _ensure_gl_context()

        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._apply_camera_params(camera_params)

        self.scn = mujoco.MjvScene(self.model, maxgeom=10000)
        self.scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        self.scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = True

        # Ensure the offscreen framebuffer is large enough for both the
        # main camera and debug render_arbitrary calls (e.g. 1920×1080).
        self.model.vis.global_.offwidth = max(self.camera_width, 1920)
        self.model.vis.global_.offheight = max(self.camera_height, 1080)

        # Fix znear for large world coordinates (same as mujoco_bimanual.py)
        extent = self.model.stat.extent
        if extent > 0:
            self.model.vis.map.znear = 0.01 / extent  # → effective znear = 0.01m

        self.ctx = mujoco.MjrContext(
            self.model, mujoco.mjtFontScale.mjFONTSCALE_150
        )
        self.viewport = mujoco.MjrRect(
            0, 0, self.camera_width, self.camera_height
        )

        # Pre-create reusable rendering objects (avoid per-frame allocation)
        self._render_cam = mujoco.MjvCamera()
        self._render_cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self._render_vopt = mujoco.MjvOption()
        for i in range(mujoco.mjNGROUP):
            self._render_vopt.geomgroup[i] = 1 if i <= 2 else 0  # visual only, no collision
            self._render_vopt.sitegroup[i] = 0
        self._render_pert = mujoco.MjvPerturb()
        self._seg_scn = mujoco.MjvScene(self.model, maxgeom=10000)
        self._seg_scn.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = True
        self._seg_scn.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = True

        # Also add a named camera to the model for convenience
        self._add_named_camera(camera_params)

    def _add_named_camera(self, camera_params: MujocoCameraParams):
        """Ensure the named camera exists in the model and set its params."""
        try:
            cam_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_params.name
            )
            if cam_id >= 0:
                self.model.cam_pos[cam_id] = camera_params.pos
                self.model.cam_quat[cam_id] = camera_params.ori_wxyz
                self.model.cam_fovy[cam_id] = camera_params.fov
                self._apply_intrinsics(cam_id, camera_params)
                self._named_cam_id = cam_id
            else:
                self._named_cam_id = -1
        except Exception:
            self._named_cam_id = -1

    def _apply_intrinsics(self, cam_id: int, camera_params: MujocoCameraParams):
        """Apply full camera intrinsics (fx, fy, cx, cy) to the MuJoCo camera.

        MuJoCo 3.x uses ``cam_intrinsic`` (focal lengths + principal point in
        metric units) together with ``cam_sensorsize`` to define the projection.
        When ``sensorsize != (0, 0)`` MuJoCo ignores ``fovy`` and uses these
        intrinsic parameters instead.

        The conversion uses an arbitrary pixel-to-metric scale that cancels out.
        """
        fx, fy = camera_params.focalpixel          # pixels
        img_h, img_w = camera_params.resolution     # pixels

        # Skip if intrinsics are not meaningful
        if fx <= 0 or fy <= 0:
            return

        PIXEL_SIZE = 1e-5  # arbitrary metric scale; cancels in the ratio

        self.model.cam_sensorsize[cam_id] = [
            img_w * PIXEL_SIZE,
            img_h * PIXEL_SIZE,
        ]
        # principalpixel is [img_w/2 - cx, cy - img_h/2] from the processor.
        # MuJoCo convention verified empirically:
        #   positive ppx → image shifts left  (matches img_w/2 - cx when cx > center)
        #   positive ppy → image shifts down   (matches cy - img_h/2 when cy > center)
        self.model.cam_intrinsic[cam_id] = [
            fx * PIXEL_SIZE,
            fy * PIXEL_SIZE,
            camera_params.principalpixel[0] * PIXEL_SIZE,
            camera_params.principalpixel[1] * PIXEL_SIZE,
        ]
        self.model.cam_resolution[cam_id] = [img_w, img_h]

    def _apply_camera_params(self, p: MujocoCameraParams):
        """Apply camera parameters to the free camera."""
        # For free camera, we set lookat/distance/azimuth/elevation
        # OR we can use a named camera. Let's prefer the named camera approach.
        # Store for later use
        self._current_camera_params = p

    def _reset_to_home(self):
        """Reset robot to home keyframe and warm up IK."""
        try:
            key_id = self.model.key("home").id
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        except Exception:
            mujoco.mj_resetData(self.model, self.data)

        # Clamp joints to valid ranges (some joints like Panda joint4,
        # FR3 joint4/joint6 have ranges that don't include 0).
        # Use range midpoint instead of boundary to give IK a better start.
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

    # Explicit gripper body names for robots whose XML naming doesn't
    # contain standard keywords (e.g. "finger", "gripper", etc.)
    _GRIPPER_BODY_NAMES = {
        "AlohaAgilex": ["link7", "link8"],
        "Piper":       ["link7", "link8"],
        "ARXL5":       ["link7", "link8"],
    }

    # Per-robot minimal gripper: only fingertips / contact surfaces
    _MINIMAL_GRIPPER_BODY_NAMES = {
        "Panda":       ["left_finger", "right_finger"],
        "FR3":         ["left_finger", "right_finger"],
        "Kinova3":     ["left_driver", "left_coupler", "left_spring_link", "left_follower", "left_pad",
                        "right_driver", "right_coupler", "right_spring_link", "right_follower", "right_pad"],
        "IIWA":        ["left_driver", "left_coupler", "left_spring_link", "left_follower", "left_pad",
                        "right_driver", "right_coupler", "right_spring_link", "right_follower", "right_pad"],
        "Jaco":        ["thumb_proximal", "thumb_distal", "index_proximal", "index_distal",
                        "pinky_proximal", "pinky_distal"],
        "UR5e":        ["left_driver", "left_coupler", "left_spring_link", "left_follower",
                        "left_pad", "left_silicone_pad",
                        "right_driver", "right_coupler", "right_spring_link", "right_follower",
                        "right_pad", "right_silicone_pad"],
        "UR10e":       ["left_driver", "left_coupler", "left_spring_link", "left_follower",
                        "left_pad", "left_silicone_pad",
                        "right_driver", "right_coupler", "right_spring_link", "right_follower",
                        "right_pad", "right_silicone_pad"],
        "Sawyer":      ["l_finger", "l_finger_tip", "r_finger", "r_finger_tip"],
        "xArm7":       ["left_outer_knuckle", "left_finger", "left_inner_knuckle",
                        "right_outer_knuckle", "right_finger", "right_inner_knuckle"],
        "ViperX":      ["left_finger_link", "right_finger_link"],
        "WidowX":      ["wx250s/left_finger_link", "wx250s/right_finger_link"],
        "ARXL5":       ["link7", "link8"],
        "Piper":       ["link7", "link8"],
        "SOArm100":    ["Fixed_Jaw", "Moving_Jaw"],
        "YAM":         ["link_left_finger", "link_right_finger"],
        "AlohaAgilex": ["link7", "link8"],
    }

    def _find_gripper_body_ids(self) -> set:
        """Identify body IDs that belong to the gripper (for segmentation)."""
        if self.minimal_gripper_mask:
            # Use per-robot explicit mapping for precise control
            explicit_names = self._MINIMAL_GRIPPER_BODY_NAMES.get(self.robot_name, [])
            ids = set()
            for i in range(self.model.nbody):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
                if name and name in explicit_names:
                    ids.add(i)
            return ids

        gripper_keywords = ["finger", "gripper", "hand", "thumb", "index", "pinky",
                            "driver", "coupler", "follower", "spring_link",
                            "carriage", "jaw", "pad", "silicone", "knuckle"]
        explicit_names = self._GRIPPER_BODY_NAMES.get(self.robot_name, [])
        ids = set()
        for i in range(self.model.nbody):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            if not name:
                continue
            if name in explicit_names:
                ids.add(i)
            elif any(kw in name.lower() for kw in gripper_keywords):
                ids.add(i)
        return ids

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def move_to_target_state(
        self, state: dict, init: bool = False, render: bool = True
    ) -> Dict[str, Any]:
        """
        Move robot to target state and optionally render.

        Args:
            state: dict with keys "pos", "ori_xyzw", "gripper_pos"
            init: if True, use longer settling time
            render: if False, skip rendering and mask generation
                    (only compute IK + tracking error)

        Returns:
            dict with keys:
                robot_mask, gripper_mask, rgb_img, depth_img,
                robot_pos, pos_err, {cam}_img (for debug cameras)
                (image/mask keys are None when render=False)
        """
        pos_target = np.asarray(state["pos"])
        ori_xyzw = np.asarray(state["ori_xyzw"])
        gripper_pos = state["gripper_pos"]

        # ── 1. Set IK target ────────────────────────────────
        quat_wxyz = np.array([ori_xyzw[3], ori_xyzw[0], ori_xyzw[1], ori_xyzw[2]])
        rotation = mink.SO3(wxyz=quat_wxyz)
        pos_world = pos_target + self.robot_base_pos
        T_wt = mink.SE3.from_rotation_and_translation(rotation, pos_world)
        self.end_effector_task.set_target(T_wt)

        # ── 2. Solve IK ────────────────────────────────────
        self._solve_ik(gripper_pos, smooth=not init)

        # ── 3. Forward kinematics ───────────────────────────
        mujoco.mj_forward(self.model, self.data)
        # Sync IK configuration to actual (smoothed) qpos so the next
        # frame's warm-start matches the real robot state.
        self.configuration.update(self.data.qpos)

        # ── 4. Render (skipped when render=False) ───────────
        if render:
            rgb, depth = self._render()
            robot_mask, gripper_mask = self._generate_masks(depth)
        else:
            rgb = depth = robot_mask = gripper_mask = None

        # ── 5. Tracking error ───────────────────────────────
        actual_eef_pos = self.data.site_xpos[self._eef_site_id].copy()
        robot_pos = actual_eef_pos - self.robot_base_pos
        pos_err = float(np.linalg.norm(robot_pos - pos_target))

        # Orientation error (geodesic angle in radians)
        actual_mat = self.data.site_xmat[self._eef_site_id].reshape(3, 3)
        actual_rot = Rotation.from_matrix(actual_mat)
        target_rot = Rotation.from_quat(ori_xyzw)  # scipy uses xyzw
        ori_err = float((actual_rot.inv() * target_rot).magnitude())

        output: Dict[str, Any] = {
            "robot_mask": robot_mask,
            "gripper_mask": gripper_mask,
            "rgb_img": rgb,
            "depth_img": depth,
            "robot_pos": robot_pos,
            "pos_err": pos_err,
            "ori_err": ori_err,
        }

        # ── 6. Debug cameras ──
        if render:
            for cam in self.debug_cameras:
                output[f"{cam}_img"] = self._render_debug_camera(cam)

        return output

    def update_camera(self, camera_params: MujocoCameraParams) -> None:
        """Dynamically update camera pose (per-frame extrinsics).

        Note: no mj_forward needed here — camera parameters are model-level
        and take effect at the next mjv_updateScene call (in _render).
        """
        if self._named_cam_id >= 0:
            self.model.cam_pos[self._named_cam_id] = camera_params.pos
            self.model.cam_quat[self._named_cam_id] = camera_params.ori_wxyz
            self.model.cam_fovy[self._named_cam_id] = camera_params.fov
            self._apply_intrinsics(self._named_cam_id, camera_params)
        self._current_camera_params = camera_params

    def get_observations(self) -> Dict[str, np.ndarray]:
        """
        Get current robot state observations.
        Replaces ``env.env._get_observations()``.
        """
        eef_pos = self.data.site_xpos[self._eef_site_id].copy()
        eef_mat = self.data.site_xmat[self._eef_site_id].reshape(3, 3).copy()
        eef_quat = Rotation.from_matrix(eef_mat).as_quat(scalar_first=False)  # xyzw

        joint_pos = self.data.qpos[:self.arm_dof].copy()
        gripper_qpos = self.data.qpos[self.gripper_joint_ids].copy() if self.gripper_joint_ids else np.zeros(2)

        return {
            "robot0_eef_pos": eef_pos,
            "robot0_eef_quat": eef_quat,
            "robot0_joint_pos": joint_pos,
            "robot0_gripper_qpos": gripper_qpos,
        }

    def close(self):
        """Clean up rendering resources."""
        if hasattr(self, 'ctx') and self.ctx is not None:
            try:
                self.ctx.free()
            except Exception:
                pass
            self.ctx = None

    # ------------------------------------------------------------------
    # IK solving
    # ------------------------------------------------------------------

    def _solve_ik(self, gripper_pos: float, smooth: bool = True):
        """Run IK loop and apply gripper control with optional temporal smoothing."""
        # IK loop (arm only)
        for _ in range(self.IK_MAX_ITERS):
            vel = mink.solve_ik(
                self.configuration, self.tasks,
                self._rate.dt, self.IK_SOLVER, self.IK_DAMPING,
            )
            self.configuration.integrate_inplace(vel, self._rate.dt)
            err = self.end_effector_task.compute_error(self.configuration)
            if (np.linalg.norm(err[:3]) <= self.IK_POS_THRESHOLD
                    and np.linalg.norm(err[3:]) <= self.IK_ORI_THRESHOLD):
                break

        # ── Temporal smoothing (EMA) on arm joint positions ──────────
        # Only applied during sequential per-frame tracking (smooth=True).
        # Disabled during base evaluation where keyframes are non-sequential.
        raw_qpos = self.configuration.q[self._arm_joint_ids].copy()

        if smooth and self._prev_arm_qpos is not None and self.ARM_SMOOTHING_ALPHA < 1.0:
            smoothed = (self.ARM_SMOOTHING_ALPHA * raw_qpos
                        + (1.0 - self.ARM_SMOOTHING_ALPHA) * self._prev_arm_qpos)
        else:
            smoothed = raw_qpos

        self._prev_arm_qpos = smoothed.copy()

        # Apply smoothed solution to qpos (arm joints only)
        self.data.qpos[self._arm_joint_ids] = smoothed

        # Set gripper kinematically (after IK, before mj_forward)
        self._set_gripper(gripper_pos)

    def _set_gripper(self, gripper_width: float):
        """Set gripper opening kinematically via calibration lookup table.

        Converts gripper_width → ctrl_value, then interpolates the
        pre-calibrated qpos for every gripper joint.  No physics steps needed.
        """
        min_w, max_w = self.gripper_limits
        gripper_width = np.clip(gripper_width, min_w, max_w)

        open_val = self.gripper_config["open"]
        close_val = self.gripper_config["close"]
        ctrl_val = np.interp(gripper_width, [min_w, max_w], [close_val, open_val])

        cal = self._gripper_cal_cache
        if cal is not None:
            for adr, qpos_arr in zip(cal["adrs"], cal["qpos"]):
                self.data.qpos[adr] = np.interp(ctrl_val, cal["ctrl"], qpos_arr)
        elif self.robot_name in GRIPPER_KINEMATIC_MAP:
            # Deterministic kinematic mapping — set joint qpos directly.
            for joint_name, formula in GRIPPER_KINEMATIC_MAP[self.robot_name]:
                jid = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                if jid < 0:
                    continue
                if formula == "interp":
                    self.data.qpos[jid] = ctrl_val
                elif formula == "neg_interp":
                    self.data.qpos[jid] = -ctrl_val
                elif formula == "zero":
                    self.data.qpos[jid] = 0.0
                elif formula == "half_width":
                    self.data.qpos[jid] = gripper_width / 2.0
                elif formula == "neg_half_width":
                    self.data.qpos[jid] = -(gripper_width / 2.0)
        else:
            # Fallback: physics settling for complex linkage grippers
            # (Kinova3, Jaco, IIWA, UR5e, xArm7, UR10e)
            for actuator_name in self.gripper_config["actuators"]:
                act_id = self.model.actuator(actuator_name).id
                val = ctrl_val
                if "flip" in self.gripper_config and actuator_name in self.gripper_config["flip"]:
                    val = -val
                self.data.ctrl[act_id] = val

            arm_ids = np.array(self._arm_joint_ids)
            arm_dof_ids = np.array([self.model.jnt_dofadr[j] for j in self._arm_joint_ids])
            arm_qpos_save = self.data.qpos[arm_ids].copy()
            self.data.qvel[:] = 0

            for jid, aid in self._arm_joint_to_actuator.items():
                self.data.ctrl[aid] = self.data.qpos[jid]

            for _ in range(self.GRIPPER_SETTLE_STEPS):
                mujoco.mj_step(self.model, self.data)
                self.data.qpos[arm_ids] = arm_qpos_save
                self.data.qvel[arm_dof_ids] = 0

            self.data.qpos[arm_ids] = arm_qpos_save
            self.data.qvel[:] = 0

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render(self) -> Tuple[np.ndarray, np.ndarray]:
        """Render RGB and depth using MuJoCo native pipeline.

        Returns:
            rgb: float64 [0, 1] array (H, W, 3)
            depth: float32 array (H, W) in **linear metric** units (meters).
                   Background pixels are at the far-plane distance.
        """
        rgb = np.zeros((self.camera_height, self.camera_width, 3), dtype=np.uint8)
        depth_ndc = np.zeros((self.camera_height, self.camera_width), dtype=np.float32)

        # Use named camera if available
        if self._named_cam_id >= 0:
            self._render_cam.fixedcamid = self._named_cam_id
            cam = self._render_cam
        else:
            cam = self.cam

        mujoco.mjv_updateScene(
            self.model, self.data,
            self._render_vopt, self._render_pert,
            cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn,
        )
        mujoco.mjr_render(self.viewport, self.scn, self.ctx)
        mujoco.mjr_readPixels(rgb, depth_ndc, self.viewport, self.ctx)

        # MuJoCo renders bottom-up; flip vertically
        rgb = np.flipud(rgb)
        depth_ndc = np.flipud(depth_ndc)

        # Convert NDC depth [0, 1] to linear (real-world metric) depth.
        # MuJoCo uses: near = znear * extent, far = zfar * extent.
        # OpenGL depth linearization: z = near * far / (far - d * (far - near))
        depth_linear = self._ndc_to_linear_depth(depth_ndc)

        # Normalise rgb to [0, 1] float to match robosuite convention
        rgb_float = rgb.astype(np.float64) / 255.0

        return rgb_float, depth_linear

    def _ndc_to_linear_depth(self, depth_ndc: np.ndarray) -> np.ndarray:
        """Convert MuJoCo NDC depth [0, 1] to linear metric depth (meters)."""
        extent = float(self.model.stat.extent)
        near = float(self.model.vis.map.znear) * extent
        far = float(self.model.vis.map.zfar) * extent
        denom = far - depth_ndc * (far - near)
        denom = np.where(np.abs(denom) < 1e-10, 1e-10, denom)
        return (near * far / denom).astype(np.float32)

    def _generate_masks(
        self, depth: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate robot and gripper masks using segmentation rendering.

        Returns:
            robot_mask: non-gripper robot body pixels
            gripper_mask: gripper body pixels
        """
        # Use segmentation rendering for both masks
        robot_mask, gripper_mask = self._render_segmentation_masks()
        return robot_mask, gripper_mask

    def _render_segmentation_masks(self) -> Tuple[np.ndarray, np.ndarray]:
        """Render segmentation to produce both robot and gripper masks."""
        if self._named_cam_id >= 0:
            self._render_cam.fixedcamid = self._named_cam_id
            cam = self._render_cam
        else:
            cam = self.cam

        mujoco.mjv_updateScene(
            self.model, self.data,
            self._render_vopt, self._render_pert,
            cam, mujoco.mjtCatBit.mjCAT_ALL, self._seg_scn,
        )
        mujoco.mjr_render(self.viewport, self._seg_scn, self.ctx)

        seg_rgb = np.zeros(
            (self.camera_height, self.camera_width, 3), dtype=np.uint8
        )
        mujoco.mjr_readPixels(seg_rgb, None, self.viewport, self.ctx)
        seg_rgb = np.flipud(seg_rgb)

        # Decode scene geom indices from RGB
        seg_ids = (
            seg_rgb[:, :, 0].astype(np.int32)
            + seg_rgb[:, :, 1].astype(np.int32) * 256
            + seg_rgb[:, :, 2].astype(np.int32) * 65536
            - 1
        )

        # Build scene-geom-index → model-geom-id lookup.
        # Segmentation IDs are scene indices, not model geom IDs.
        scene_to_model = {}
        for si in range(self._seg_scn.ngeom):
            scene_to_model[si] = self._seg_scn.geoms[si].objid

        robot_mask = np.zeros(
            (self.camera_height, self.camera_width), dtype=np.uint8
        )
        gripper_mask = np.zeros(
            (self.camera_height, self.camera_width), dtype=np.uint8
        )

        for scene_idx in np.unique(seg_ids):
            if scene_idx < 0 or scene_idx >= self._seg_scn.ngeom:
                continue
            geom_id = scene_to_model.get(scene_idx, -1)
            if geom_id < 0 or geom_id >= self.model.ngeom:
                continue
            body_id = self.model.geom_bodyid[geom_id]
            if body_id == 0:
                continue  # skip world/scene geoms (ground, lights, etc.)
            pixel_mask = seg_ids == scene_idx
            if body_id in self._gripper_body_ids:
                gripper_mask[pixel_mask] = 1
            else:
                robot_mask[pixel_mask] = 1

        return robot_mask, gripper_mask

    def _render_debug_camera(self, camera_name: str, green_bg: bool = False) -> np.ndarray:
        """Render from a debug camera (e.g., birdview)."""
        try:
            cam_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name
            )
        except Exception:
            return np.zeros(
                (self.camera_height, self.camera_width, 3), dtype=np.float64
            )

        if cam_id < 0:
            return np.zeros(
                (self.camera_height, self.camera_width, 3), dtype=np.float64
            )

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = cam_id

        rgb = np.zeros(
            (self.camera_height, self.camera_width, 3), dtype=np.uint8
        )
        mujoco.mjv_updateScene(
            self.model, self.data,
            mujoco.MjvOption(), mujoco.MjvPerturb(),
            cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn,
        )
        mujoco.mjr_render(self.viewport, self.scn, self.ctx)
        mujoco.mjr_readPixels(rgb, None, self.viewport, self.ctx)
        rgb = np.flipud(rgb)

        if green_bg:
            # Render segmentation to get robot mask
            seg = np.zeros((self.camera_height, self.camera_width, 3), dtype=np.uint8)
            self.scn.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = 1
            self.scn.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = 1
            mujoco.mjr_render(self.viewport, self.scn, self.ctx)
            mujoco.mjr_readPixels(seg, None, self.viewport, self.ctx)
            self.scn.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = 0
            self.scn.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = 0
            seg = np.flipud(seg)
            # Background pixels have seg id = 0 (all channels 0)
            bg_mask = (seg.sum(axis=2) == 0)
            rgb[bg_mask] = [0, 200, 0]

        return rgb.astype(np.float64) / 255.0

    def render_topview(self, width: int, height: int,
                       pos=(0.15, 0, 0.8), fovy=60) -> np.ndarray:
        """Render top-down view with green background (robot only, no ground)."""
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [pos[0], pos[1], 0]
        cam.distance = pos[2]
        cam.elevation = -90
        cam.azimuth = 90

        vp = mujoco.MjrRect(0, 0, width, height)
        vopt = mujoco.MjvOption()
        for i in range(6):
            vopt.geomgroup[i] = 1 if i <= 2 else 0
            vopt.sitegroup[i] = 0

        mujoco.mjv_updateScene(
            self.model, self.data, vopt, mujoco.MjvPerturb(),
            cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn,
        )
        mujoco.mjr_render(vp, self.scn, self.ctx)
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(rgb, None, vp, self.ctx)
        rgb = np.flipud(rgb)

        bg = (rgb.astype(np.int32).sum(axis=2) == 0)
        rgb[bg] = [0, 200, 0]
        return rgb

    def render_arbitrary(self, width: int, height: int,
                         camera_name: str = None, camera_id: int = -1,
                         green_bg: bool = False) -> np.ndarray:
        """Render at arbitrary resolution from a named or indexed camera.

        Returns uint8 RGB array (H, W, 3), already flipped.
        If green_bg=True, background pixels are replaced with green.
        """
        if camera_name is not None:
            camera_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name
            )
        if camera_id < 0:
            return np.zeros((height, width, 3), dtype=np.uint8)

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = camera_id

        vp = mujoco.MjrRect(0, 0, width, height)

        mujoco.mjv_updateScene(
            self.model, self.data,
            mujoco.MjvOption(), mujoco.MjvPerturb(),
            cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn,
        )
        mujoco.mjr_render(vp, self.scn, self.ctx)

        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        if green_bg:
            depth = np.zeros((height, width), dtype=np.float32)
            mujoco.mjr_readPixels(rgb, depth, vp, self.ctx)
            rgb = np.flipud(rgb)
            depth = np.flipud(depth)
            bg_mask = depth >= depth.max() * 0.999
            rgb[bg_mask] = [0, 200, 0]
        else:
            mujoco.mjr_readPixels(rgb, None, vp, self.ctx)
            rgb = np.flipud(rgb)
        return rgb

    # ------------------------------------------------------------------
    # Observation history (compat with old TwinRobot)
    # ------------------------------------------------------------------

    def reset(self):
        """Reset to home and clear history."""
        self._reset_to_home()
        self.obs_history = deque()
        self._prev_arm_qpos = None  # Clear EMA state for fresh start
