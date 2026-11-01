"""
Pure MuJoCo bimanual robot twin (no robosuite dependency).

Composes two robot arms in a single MuJoCo scene using XML
manipulation, then uses mink for dual IK and native MuJoCo rendering.

Drop-in replacement for TwinBimanualRobot with identical output interface.
"""

import os
os.environ.setdefault("MUJOCO_GL", os.environ.get("PYOPENGL_PLATFORM", "osmesa"))
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import re
import copy
import pathlib
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import mink
from collections import deque
from typing import Tuple, Dict, List, Optional, Any
from scipy.spatial.transform import Rotation
from loop_rate_limiters import RateLimiter

from ego2robot.processors.robot_inpaint.mujoco_twin_robot import (
    MujocoCameraParams,
    XML_PATH,
    GRIPPER_JOINT_IDS,
    GRIPPER_RANGES,
    GRIPPER_PHYSICAL_LIMITS,
    GRIPPER_KINEMATIC_MAP,
    GRIPPER_CALIBRATION,
    ARM_DOF,
    _ensure_gl_context,
)



# ============================================================
# XML composition helpers
# ============================================================

# Attributes whose values are MuJoCo object names/references
_NAME_ATTRS = frozenset({
    "name", "joint", "body1", "body2", "site", "target",
    "joint1", "joint2", "tendon", "tendon1", "tendon2", "actuator",
    "mesh", "material", "texture", "class", "childclass",
    "objname", "refname", "body", "geom", "site1", "site2",
})


def _prefix_element(elem: ET.Element, prefix: str) -> None:
    """Recursively prefix all name-bearing attributes in an ElementTree element."""
    for attr_name in list(elem.attrib.keys()):
        if attr_name in _NAME_ATTRS:
            elem.set(attr_name, prefix + elem.get(attr_name))
    for child in elem:
        _prefix_element(child, prefix)


def _ensure_asset_names(root: ET.Element) -> None:
    """Add explicit name attributes to mesh/texture elements that rely on auto-naming.

    MuJoCo auto-derives names from the ``file`` attribute when ``name`` is absent:
    it strips both the directory path and the file extension.
    For bimanual composition we need explicit names so they can be prefixed.
    """
    for asset in root.findall("asset"):
        for elem in asset:
            if elem.tag in ("mesh", "texture", "hfield"):
                if elem.get("name") is None and elem.get("file"):
                    filepath = elem.get("file")
                    # MuJoCo uses basename without extension as auto-name
                    basename = filepath.rsplit("/", 1)[-1]
                    name = basename.rsplit(".", 1)[0] if "." in basename else basename
                    elem.set("name", name)


def _resolve_asset_paths(root: ET.Element, scene_dir: pathlib.Path) -> None:
    """Make all file references in asset elements absolute.

    This is necessary because the combined XML is loaded from a string
    (not a file), so MuJoCo has no base directory for relative path
    resolution.  We resolve mesh files against ``meshdir`` from the
    original ``<compiler>`` and texture/hfield files against the XML
    file directory (MuJoCo default when ``texturedir`` is unset).
    """
    compiler = root.find("compiler")
    meshdir = scene_dir
    texturedir = scene_dir
    if compiler is not None:
        if compiler.get("meshdir"):
            meshdir = scene_dir / compiler.get("meshdir")
        if compiler.get("texturedir"):
            texturedir = scene_dir / compiler.get("texturedir")

    for asset in root.findall("asset"):
        for elem in asset:
            fpath = elem.get("file")
            if not fpath:
                continue
            if elem.tag == "mesh":
                base = meshdir
            elif elem.tag in ("texture", "hfield"):
                base = texturedir
            else:
                continue
            # Only resolve if not already absolute
            if not fpath.startswith("/"):
                elem.set("file", str(base / fpath))


def _merge_sections(scene_parent: ET.Element, tag: str,
                    root0: ET.Element, root1: ET.Element) -> None:
    """Merge children of a top-level section from two robot roots into *scene_parent*."""
    sections_0 = root0.findall(tag)
    sections_1 = root1.findall(tag)
    if not sections_0 and not sections_1:
        return
    section = ET.SubElement(scene_parent, tag)
    for s in sections_0:
        for child in s:
            section.append(child)
    for s in sections_1:
        for child in s:
            section.append(child)


def _build_bimanual_scene_xml(
    robot_name: str,
    robot0_pos: np.ndarray,
    robot1_pos: np.ndarray,
    robot0_quat: Optional[np.ndarray] = None,
    robot1_quat: Optional[np.ndarray] = None,
    camera_params: Optional[MujocoCameraParams] = None,
) -> str:
    """
    Build a MuJoCo XML string containing two copies of the same robot
    using proper XML parsing and section-level composition.

    Each robot's object names are prefixed with ``robot0_`` / ``robot1_``
    to avoid conflicts.  Top-level sections (``<default>``, ``<asset>``,
    ``<worldbody>``, ``<actuator>``, …) are merged correctly so that the
    result is a single valid MJCF document.
    """
    xml_path = XML_PATH[robot_name]
    scene_dir = xml_path.parent
    robot_xml_name = _find_robot_model_file(scene_dir)
    robot_xml_path = scene_dir / robot_xml_name

    # ── Parse robot XML ───────────────────────────────────────
    tree = ET.parse(str(robot_xml_path))
    robot_root = tree.getroot()

    # Make all asset file paths absolute (the combined XML is loaded from
    # a string, so MuJoCo has no base directory for relative resolution).
    _resolve_asset_paths(robot_root, scene_dir)

    # ── Deep-copy for two robots ──────────────────────────────
    root0 = copy.deepcopy(robot_root)
    root1 = copy.deepcopy(robot_root)

    # Ensure all mesh/texture elements have explicit names before prefixing
    _ensure_asset_names(root0)
    _ensure_asset_names(root1)

    # Prefix name-bearing attributes in relevant sections
    _sections_to_prefix = (
        "default", "asset", "worldbody", "actuator",
        "tendon", "equality", "contact", "sensor",
    )
    for tag in _sections_to_prefix:
        for elem in root0.findall(tag):
            _prefix_element(elem, "robot0_")
        for elem in root1.findall(tag):
            _prefix_element(elem, "robot1_")

    # ── Build combined scene ──────────────────────────────────
    scene = ET.Element("mujoco")
    scene.set("model", f"bimanual_{robot_name}")

    # Compiler (no meshdir needed — all file paths are absolute)
    ET.SubElement(scene, "compiler", angle="radian",
                  autolimits="true")

    # Option
    ET.SubElement(scene, "option", integrator="implicitfast")

    # Visual
    visual = ET.SubElement(scene, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.6 0.6 0.6",
                  ambient="0.3 0.3 0.3", specular="0.3 0.3 0.3")
    ET.SubElement(visual, "rgba", haze="0 0 0 0")

    # Default — merge both robots' default children.
    # Bare (non-class) elements set global defaults and must appear only once.
    # Named <default class="..."> blocks are robot-specific and need both copies.
    default_section = ET.SubElement(scene, "default")
    for d in robot_root.findall("default"):           # unprefixed original
        for child in d:
            if not (child.tag == "default" and child.get("class")):
                default_section.append(copy.deepcopy(child))  # bare — once
    for d in root0.findall("default"):
        for child in d:
            if child.tag == "default" and child.get("class"):
                default_section.append(child)
    for d in root1.findall("default"):
        for child in d:
            if child.tag == "default" and child.get("class"):
                default_section.append(child)

    # Asset — shared skybox + both robots' asset elements
    asset_section = ET.SubElement(scene, "asset")
    ET.SubElement(asset_section, "texture", type="skybox", builtin="gradient",
                  rgb1="0.15 0.15 0.18", rgb2="0.01 0.01 0.02", width="512", height="3072")
    for a in root0.findall("asset"):
        for child in a:
            asset_section.append(child)
    for a in root1.findall("asset"):
        for child in a:
            asset_section.append(child)

    # Worldbody — each robot's bodies wrapped in a positioned base body
    worldbody = ET.SubElement(scene, "worldbody")
    ET.SubElement(worldbody, "light", pos="0 0 1.5",
                  dir="0 0 -1", directional="true",
                  diffuse="0.7 0.7 0.7", specular="0.35 0.35 0.35")
    ET.SubElement(worldbody, "light", pos="-1 1 1.5",
                  dir="0.4 -0.4 -1", directional="true",
                  diffuse="0.25 0.25 0.28", specular="0.1 0.1 0.1")

    if camera_params is not None:
        cam_pos = " ".join(f"{v}" for v in camera_params.pos)
        cam_quat = " ".join(f"{v}" for v in camera_params.ori_wxyz)
        ET.SubElement(worldbody, "camera", name=camera_params.name,
                      pos=cam_pos, quat=cam_quat, fovy=str(camera_params.fov))

    pos0_str = " ".join(f"{v}" for v in robot0_pos)
    quat0_str = " ".join(f"{v}" for v in (
        robot0_quat if robot0_quat is not None else [1, 0, 0, 0]))
    pos1_str = " ".join(f"{v}" for v in robot1_pos)
    quat1_str = " ".join(f"{v}" for v in (
        robot1_quat if robot1_quat is not None else [1, 0, 0, 0]))

    base0 = ET.SubElement(worldbody, "body", name="robot0_mount",
                           pos=pos0_str, quat=quat0_str)
    for wb in root0.findall("worldbody"):
        for child in wb:
            base0.append(child)

    base1 = ET.SubElement(worldbody, "body", name="robot1_mount",
                           pos=pos1_str, quat=quat1_str)
    for wb in root1.findall("worldbody"):
        for child in wb:
            base1.append(child)

    # Actuator / Tendon / Equality / Contact / Sensor — merge
    for tag in ("actuator", "tendon", "equality", "contact", "sensor"):
        _merge_sections(scene, tag, root0, root1)

    # Skip <keyframe> — positional qpos/ctrl arrays cannot be trivially
    # merged; _reset_to_home() falls back to mj_resetData().

    return ET.tostring(scene, encoding="unicode")


def _find_robot_model_file(scene_dir: pathlib.Path) -> str:
    """Find the main robot model XML (not scene.xml) in a directory."""
    scene_xml = (scene_dir / "scene.xml").read_text()
    match = re.search(r'<include\s+file="([^"]+)"', scene_xml)
    if match:
        return match.group(1)
    for candidate in scene_dir.glob("*.xml"):
        if candidate.name != "scene.xml" and "mjx" not in candidate.name:
            return candidate.name
    raise FileNotFoundError(f"No robot model XML found in {scene_dir}")


# ============================================================
# MujocoTwinBimanualRobot
# ============================================================

class MujocoTwinBimanualRobot:
    """
    Pure MuJoCo bimanual (two-arm) robot twin.

    Drop-in replacement for the robosuite-based TwinBimanualRobot.
    """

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
        n_steps_short: int = 10,
        n_steps_long: int = 75,
        debug_cameras: Optional[List[str]] = None,
        square: bool = False,
        robot0_base_pos: Optional[np.ndarray] = None,
        robot1_base_pos: Optional[np.ndarray] = None,
        robot0_base_quat: Optional[np.ndarray] = None,
        robot1_base_quat: Optional[np.ndarray] = None,
        use_raw_orientation: bool = False,
        minimal_gripper_mask: bool = False,
        enable_cross_collision: bool = False,
    ):
        self.robot_name = robot_name
        self.camera_params = camera_params
        self.camera_name = camera_params.name
        self.camera_height = camera_height
        self.minimal_gripper_mask = minimal_gripper_mask
        self.enable_cross_collision = enable_cross_collision
        self.camera_width = camera_width
        self.n_steps_short = n_steps_short
        self.n_steps_long = n_steps_long
        self.debug_cameras = list(debug_cameras) if debug_cameras else []
        self.square = square
        self.use_raw_orientation = use_raw_orientation
        self.robot_base_pos = np.zeros(3)  # Combined base (kept at origin)

        self.gripper_config = GRIPPER_RANGES[robot_name]
        self.gripper_limits = GRIPPER_PHYSICAL_LIMITS[robot_name]
        self.arm_dof = ARM_DOF[robot_name]

        # Default base positions if not provided
        r0_pos = robot0_base_pos if robot0_base_pos is not None else np.array([0, -0.3, 0])
        r1_pos = robot1_base_pos if robot1_base_pos is not None else np.array([0, 0.3, 0])

        # ── Build and load bimanual scene ─────────────────────
        scene_xml = _build_bimanual_scene_xml(
            robot_name, r0_pos, r1_pos,
            robot0_base_quat, robot1_base_quat,
            camera_params,
        )

        self._scene_xml = scene_xml  # Store for alternative rendering approaches
        self.model = mujoco.MjModel.from_xml_string(scene_xml)
        self.data = mujoco.MjData(self.model)

        # ── Find prefixed joint/site/actuator IDs ─────────────
        self._setup_dual_robot_ids()

        # ── IK setup (dual) ──────────────────────────────────
        self.configuration = mink.Configuration(self.model)

        self.ee_task_0 = mink.FrameTask(
            frame_name="robot0_attachment_site",
            frame_type="site",
            position_cost=self.TASK_POSITION_COST,
            orientation_cost=self.TASK_ORIENTATION_COST,
            lm_damping=self.TASK_LM_DAMPING,
        )
        self.ee_task_1 = mink.FrameTask(
            frame_name="robot1_attachment_site",
            frame_type="site",
            position_cost=self.TASK_POSITION_COST,
            orientation_cost=self.TASK_ORIENTATION_COST,
            lm_damping=self.TASK_LM_DAMPING,
        )
        self.posture_task = mink.PostureTask(model=self.model, cost=1e-2)
        self.tasks = [self.ee_task_0, self.ee_task_1, self.posture_task]

        # ── Rendering setup ──────────────────────────────────
        self._init_rendering(camera_params)

        print(f"[MujocoTwinBimanualRobot] {robot_name} | cam='{camera_params.name}' "
              f"res={camera_params.resolution} fov={camera_params.fov:.1f}° "
              f"fx={camera_params.focalpixel[0]:.1f} fy={camera_params.focalpixel[1]:.1f} "
              f"pp=({camera_params.principalpixel[0]:.1f}, {camera_params.principalpixel[1]:.1f})")

        # ── Reset to home ────────────────────────────────────
        self._reset_to_home()

        # ── IK rate limiter ──────────────────────────────────
        self._rate = RateLimiter(frequency=self.IK_RATE_HZ, warn=False)

        # ── Observation history ──────────────────────────────
        self.obs_history: deque = deque()
        self.num_frames = 2

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _setup_dual_robot_ids(self):
        """Find joint/site/actuator IDs for both robot prefixes."""
        # EEF site IDs
        self._eef_site_0 = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "robot0_attachment_site"
        )
        self._eef_site_1 = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "robot1_attachment_site"
        )

        # Collect all joint IDs for each robot
        self._all_joint_ids_0 = []
        self._all_joint_ids_1 = []
        self._arm_joint_ids_0 = []
        self._arm_joint_ids_1 = []
        self._gripper_joint_ids_0 = []
        self._gripper_joint_ids_1 = []

        for i in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            if name and name.startswith("robot0_"):
                self._all_joint_ids_0.append(i)
            elif name and name.startswith("robot1_"):
                self._all_joint_ids_1.append(i)

        # Separate arm vs gripper joints based on original GRIPPER_JOINT_IDS
        orig_gripper_ids = set(GRIPPER_JOINT_IDS[self.robot_name])
        for idx, jid in enumerate(self._all_joint_ids_0):
            if idx in orig_gripper_ids:
                self._gripper_joint_ids_0.append(jid)
            else:
                self._arm_joint_ids_0.append(jid)
        for idx, jid in enumerate(self._all_joint_ids_1):
            if idx in orig_gripper_ids:
                self._gripper_joint_ids_1.append(jid)
            else:
                self._arm_joint_ids_1.append(jid)

        # ── Map arm joint IDs to their actuator IDs (for ctrl pinning) ──
        all_arm_ids = self._arm_joint_ids_0 + self._arm_joint_ids_1
        self._all_arm_joint_ids = np.array(all_arm_ids)
        self._arm_joint_to_actuator = {}
        for jid in all_arm_ids:
            for ai in range(self.model.nu):
                if (self.model.actuator_trntype[ai] == mujoco.mjtTrn.mjTRN_JOINT
                        and self.model.actuator_trnid[ai, 0] == jid):
                    self._arm_joint_to_actuator[jid] = ai
                    break

        # Gripper body IDs for segmentation
        if self.minimal_gripper_mask:
            # Per-robot explicit mapping with bimanual prefixes
            from ego2robot.processors.robot_inpaint.mujoco_twin_robot import MujocoTwinRobot
            base_names = MujocoTwinRobot._MINIMAL_GRIPPER_BODY_NAMES.get(self.robot_name, [])
            explicit_prefixed = set()
            for n in base_names:
                explicit_prefixed.add(f"robot0_{n}")
                explicit_prefixed.add(f"robot1_{n}")

            self._gripper_body_ids = set()
            self._gripper_body_ids_0 = set()
            self._gripper_body_ids_1 = set()
            for i in range(self.model.nbody):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
                if not name or name not in explicit_prefixed:
                    continue
                self._gripper_body_ids.add(i)
                if name.startswith("robot0_"):
                    self._gripper_body_ids_0.add(i)
                elif name.startswith("robot1_"):
                    self._gripper_body_ids_1.add(i)
        else:
            gripper_keywords = ["finger", "gripper", "hand", "thumb", "index", "pinky",
                                "driver", "coupler", "follower", "spring_link",
                                "carriage", "jaw", "pad", "silicone", "knuckle"]
            # Explicit gripper body names for robots whose naming doesn't match keywords
            _GRIPPER_BODY_NAMES = {
                "AlohaAgilex": ["link7", "link8"],
                "Piper":       ["link7", "link8"],
                "ARXL5":       ["link7", "link8"],
            }
            explicit_names = _GRIPPER_BODY_NAMES.get(self.robot_name, [])
            # In bimanual XML, body names are prefixed with robot0_/robot1_
            explicit_prefixed = set()
            for n in explicit_names:
                explicit_prefixed.add(f"robot0_{n}")
                explicit_prefixed.add(f"robot1_{n}")

            self._gripper_body_ids = set()
            self._gripper_body_ids_0 = set()
            self._gripper_body_ids_1 = set()
            for i in range(self.model.nbody):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
                if not name:
                    continue
                is_gripper = (name in explicit_prefixed or
                              any(kw in name.lower() for kw in gripper_keywords))
                if is_gripper:
                    self._gripper_body_ids.add(i)
                    if name.startswith("robot0_"):
                        self._gripper_body_ids_0.add(i)
                    elif name.startswith("robot1_"):
                        self._gripper_body_ids_1.add(i)

        # End-effector body IDs for overlap detection: gripper bodies + 2
        # levels of parent bodies (wrist/forearm links near the EE)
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

        # Geom IDs per robot — used to temporarily disable cross-robot
        # contacts during gripper linkage settling.
        self._geom_ids_0 = []
        self._geom_ids_1 = []
        for gi in range(self.model.ngeom):
            bid = self.model.geom_bodyid[gi]
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname.startswith("robot0_"):
                self._geom_ids_0.append(gi)
            elif bname.startswith("robot1_"):
                self._geom_ids_1.append(gi)

        # Pre-compute per-geom ownership for fast segmentation mask generation.
        # 0 = unknown/world, 1 = robot0, 2 = robot1
        self._geom_owner = np.zeros(self.model.ngeom, dtype=np.int8)
        for gi in self._geom_ids_0:
            self._geom_owner[gi] = 1
        for gi in self._geom_ids_1:
            self._geom_owner[gi] = 2

        # ── Isolate cross-robot collisions via contype/conaffinity bits ──
        # robot0 geoms: UNCHANGED — keep original collision settings exactly.
        # robot1 geoms: shift all contype/conaffinity bits left by 16.
        #
        # MuJoCo contact filter: (contype_A & conaffinity_B) || (contype_B & conaffinity_A)
        # robot0 uses lower bits (0-15), robot1 uses upper bits (16-31).
        # Cross-robot AND is always 0 → no cross-robot contacts.
        # Within each robot, relative bit relationships are preserved →
        # self-collision behaviour (and XML exclude pairs) work unchanged.
        # Save original contype/conaffinity for robot1 geoms (before any shift)
        # so we can temporarily restore them for overlap detection.
        self._robot1_original_contype = {}
        self._robot1_original_conaffinity = {}
        for gi in self._geom_ids_1:
            self._robot1_original_contype[gi] = int(self.model.geom_contype[gi])
            self._robot1_original_conaffinity[gi] = int(self.model.geom_conaffinity[gi])

        if not self.enable_cross_collision:
            for gi in self._geom_ids_1:
                ct = int(self.model.geom_contype[gi])
                ca = int(self.model.geom_conaffinity[gi])
                if ct == 0 and ca == 0:
                    continue  # visual-only geom, skip
                self.model.geom_contype[gi] = ct << 16
                self.model.geom_conaffinity[gi] = ca << 16

        # Temporal smoothing state (initialised on first frame)
        self._prev_arm_qpos = None

        # ── Cache gripper calibration lookup table (per robot) ──
        cal = GRIPPER_CALIBRATION.get(self.robot_name)
        if cal is not None:
            ctrl_arr = np.asarray(cal["ctrl_values"], dtype=np.float64)
            self._gripper_cal_cache = {}
            for ridx in (0, 1):
                prefix = f"robot{ridx}_"
                adr_list = []
                qpos_arrs = []
                for j, jname in enumerate(cal["joint_names"]):
                    jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT,
                                            prefix + jname)
                    if jid < 0:
                        continue
                    adr_list.append(self.model.jnt_qposadr[jid])
                    qpos_arrs.append(np.asarray(cal["qpos"][j], dtype=np.float64))
                self._gripper_cal_cache[ridx] = {
                    "ctrl": ctrl_arr,
                    "adrs": adr_list,
                    "qpos": qpos_arrs,
                }
        else:
            self._gripper_cal_cache = None

    def detect_cross_contacts(self) -> int:
        """Detect cross-robot contacts without physics forces.

        Temporarily restores robot1's original contype/conaffinity,
        runs mj_collision to populate data.contact, counts cross-robot
        pairs, then restores the shifted (isolated) values.
        Works regardless of enable_cross_collision setting.
        """
        if not hasattr(self, '_geom_ids_0') or not hasattr(self, '_geom_ids_1'):
            return 0

        if self.enable_cross_collision:
            # Already enabled — just count from current contacts
            geom_set_0 = set(self._geom_ids_0)
            geom_set_1 = set(self._geom_ids_1)
            count = 0
            for ci in range(self.data.ncon):
                c = self.data.contact[ci]
                g1, g2 = c.geom1, c.geom2
                if (g1 in geom_set_0 and g2 in geom_set_1) or \
                   (g1 in geom_set_1 and g2 in geom_set_0):
                    count += 1
            return count

        # Save current (shifted) values
        saved_ct = {}
        saved_ca = {}
        for gi in self._geom_ids_1:
            saved_ct[gi] = int(self.model.geom_contype[gi])
            saved_ca[gi] = int(self.model.geom_conaffinity[gi])
            # Restore original values for detection
            self.model.geom_contype[gi] = self._robot1_original_contype[gi]
            self.model.geom_conaffinity[gi] = self._robot1_original_conaffinity[gi]

        # Run collision detection only (no force computation)
        mujoco.mj_collision(self.model, self.data)

        # Count cross-robot contacts
        geom_set_0 = set(self._geom_ids_0)
        geom_set_1 = set(self._geom_ids_1)
        count = 0
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            g1, g2 = c.geom1, c.geom2
            if (g1 in geom_set_0 and g2 in geom_set_1) or \
               (g1 in geom_set_1 and g2 in geom_set_0):
                count += 1

        # Restore shifted values
        for gi in self._geom_ids_1:
            self.model.geom_contype[gi] = saved_ct[gi]
            self.model.geom_conaffinity[gi] = saved_ca[gi]

        # Re-run collision with isolated settings to restore data.contact
        mujoco.mj_collision(self.model, self.data)

        return count

    def _init_rendering(self, camera_params: MujocoCameraParams):
        """Set up MuJoCo offscreen rendering."""
        _ensure_gl_context()

        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._current_camera_params = camera_params

        self.scn = mujoco.MjvScene(self.model, maxgeom=10000)
        self.scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        self.scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = True

        # Ensure the offscreen framebuffer is large enough for both the
        # main camera and debug render_arbitrary calls (e.g. 1920×1080).
        self.model.vis.global_.offwidth = max(self.camera_width, 1920)
        self.model.vis.global_.offheight = max(self.camera_height, 1080)

        # Fix znear: MuJoCo computes znear = vis.map.znear * stat.extent.
        # When world coordinates are far from origin (e.g. EgoVerse scale data
        # at [-1.9, -57, 26]), stat.extent is huge (~57m), making znear ~0.57m
        # which clips objects closer than that. Fix by setting znear relative
        # to actual camera-to-scene distance instead of global extent.
        # Target: znear = 0.01m (1cm), regardless of world coordinate magnitude.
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

        # Named camera
        try:
            self._named_cam_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_params.name
            )
            if self._named_cam_id >= 0:
                self._apply_intrinsics(self._named_cam_id, camera_params)
        except Exception:
            self._named_cam_id = -1

    def _apply_intrinsics(self, cam_id: int, camera_params: MujocoCameraParams):
        """Apply full camera intrinsics (fx, fy, cx, cy) to the MuJoCo camera.

        See MujocoTwinRobot._apply_intrinsics for detailed documentation.
        """
        fx, fy = camera_params.focalpixel
        img_h, img_w = camera_params.resolution

        if fx <= 0 or fy <= 0:
            return

        PIXEL_SIZE = 1e-5

        self.model.cam_sensorsize[cam_id] = [
            img_w * PIXEL_SIZE,
            img_h * PIXEL_SIZE,
        ]
        self.model.cam_intrinsic[cam_id] = [
            fx * PIXEL_SIZE,
            fy * PIXEL_SIZE,
            camera_params.principalpixel[0] * PIXEL_SIZE,
            camera_params.principalpixel[1] * PIXEL_SIZE,
        ]
        self.model.cam_resolution[cam_id] = [img_w, img_h]

    def _reset_to_home(self):
        """Reset both robots to home configuration."""
        # Try to find home keyframe (may not exist in composed scene)
        try:
            key_id = self.model.key("home").id
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        except Exception:
            mujoco.mj_resetData(self.model, self.data)

        # Clamp all joint positions to their valid ranges.
        # mj_resetData sets qpos=0, but some joints (e.g. Panda joint4,
        # FR3 joint4/joint6, WidowX/ViperX slide grippers) have ranges
        # that don't include 0.  Starting at the boundary causes the IK
        # solver to get stuck, so we move them to the range midpoint.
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

    def move_to_target_state(
        self, state: dict, init: bool = False, render: bool = True
    ) -> Dict[str, Any]:
        """
        Move both robot arms to target states and optionally render.

        Args:
            state: dict with keys:
                "pos": [right_pos, left_pos]
                "ori_xyzw": [right_ori, left_ori]
                "gripper_pos": [right_gripper, left_gripper]
            render: if False, skip rendering and mask generation
                    (only compute IK + tracking error)

        Returns:
            dict with robot_mask, gripper_mask, rgb_img, depth_img,
                 robot_pos, left_pos_err, right_pos_err, {cam}_img
                 (image/mask keys are None when render=False)
        """
        pos_right = np.asarray(state["pos"][0])
        pos_left = np.asarray(state["pos"][1])
        ori_right = np.asarray(state["ori_xyzw"][0])
        ori_left = np.asarray(state["ori_xyzw"][1])
        grip_right = state["gripper_pos"][0]
        grip_left = state["gripper_pos"][1]

        # ── 1. Set IK targets ───────────────────────────────
        self._set_ik_target(self.ee_task_0, pos_right, ori_right)
        self._set_ik_target(self.ee_task_1, pos_left, ori_left)

        # ── 2. Solve dual IK ────────────────────────────────
        self._solve_dual_ik(grip_right, grip_left, smooth=not init)

        # ── 3. Contact-aware physics settling ─────────────────
        # Pin all actuators to the IK solution, then run a few mj_step
        # so MuJoCo contact forces push overlapping links apart.
        self._settle_contacts()

        # ── 4. Render (skipped when render=False) ────────────
        if render:
            rgb, depth = self._render()
            robot_mask, gripper_mask, robot0_mask, robot1_mask, end0_mask, end1_mask = self._generate_masks(depth)
        else:
            rgb = depth = None
            robot_mask = gripper_mask = robot0_mask = robot1_mask = end0_mask = end1_mask = None

        # ── 5. Tracking errors ───────────────────────────────
        actual_right = self.data.site_xpos[self._eef_site_0].copy()
        actual_left = self.data.site_xpos[self._eef_site_1].copy()
        right_pos_err = float(np.linalg.norm(actual_right - pos_right))
        left_pos_err = float(np.linalg.norm(actual_left - pos_left))

        # Orientation errors (geodesic angle in radians)
        right_mat = self.data.site_xmat[self._eef_site_0].reshape(3, 3)
        right_ori_err = float(
            (Rotation.from_matrix(right_mat).inv() * Rotation.from_quat(ori_right)).magnitude()
        )
        left_mat = self.data.site_xmat[self._eef_site_1].reshape(3, 3)
        left_ori_err = float(
            (Rotation.from_matrix(left_mat).inv() * Rotation.from_quat(ori_left)).magnitude()
        )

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
            "right_ori_err": right_ori_err,
            "left_ori_err": left_ori_err,
        }

        if render:
            for cam in self.debug_cameras:
                output[f"{cam}_img"] = self._render_debug_camera(cam)

        return output

    def update_camera(self, camera_params: MujocoCameraParams) -> None:
        """Dynamically update camera pose.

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
        """Get current state of both robot arms."""
        def _get_eef_obs(site_id, joint_ids, gripper_ids, prefix):
            eef_pos = self.data.site_xpos[site_id].copy()
            eef_mat = self.data.site_xmat[site_id].reshape(3, 3).copy()
            eef_quat = Rotation.from_matrix(eef_mat).as_quat(scalar_first=False)
            joint_pos = self.data.qpos[joint_ids].copy() if joint_ids else np.zeros(self.arm_dof)
            gripper_qpos = self.data.qpos[gripper_ids].copy() if gripper_ids else np.zeros(2)
            return {
                f"{prefix}_eef_pos": eef_pos,
                f"{prefix}_eef_quat": eef_quat,
                f"{prefix}_joint_pos": joint_pos,
                f"{prefix}_gripper_qpos": gripper_qpos,
            }

        obs = {}
        obs.update(_get_eef_obs(
            self._eef_site_0, self._arm_joint_ids_0,
            self._gripper_joint_ids_0, "robot0"
        ))
        obs.update(_get_eef_obs(
            self._eef_site_1, self._arm_joint_ids_1,
            self._gripper_joint_ids_1, "robot1"
        ))
        return obs

    def close(self):
        """Clean up."""
        if hasattr(self, 'ctx') and self.ctx is not None:
            try:
                self.ctx.free()
            except Exception:
                pass
            self.ctx = None

    # ------------------------------------------------------------------
    # IK solving
    # ------------------------------------------------------------------

    def _set_ik_target(self, task: mink.FrameTask, pos: np.ndarray, ori_xyzw: np.ndarray):
        """Set IK target from position + quaternion (xyzw)."""
        quat_wxyz = np.array([ori_xyzw[3], ori_xyzw[0], ori_xyzw[1], ori_xyzw[2]])
        rotation = mink.SO3(wxyz=quat_wxyz)
        T_wt = mink.SE3.from_rotation_and_translation(rotation, pos)
        task.set_target(T_wt)

    def _solve_dual_ik(self, grip_right: float, grip_left: float, smooth: bool = True):
        """Solve IK for both arms simultaneously with optional temporal smoothing."""
        # Joint IK loop (both arms solved simultaneously)
        for _ in range(self.IK_MAX_ITERS):
            vel = mink.solve_ik(
                self.configuration, self.tasks,
                self._rate.dt, self.IK_SOLVER, self.IK_DAMPING,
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

        # ── Temporal smoothing (EMA) on arm joint positions ──────────
        # Only applied during sequential per-frame tracking (smooth=True).
        # Disabled during base evaluation where keyframes are non-sequential.
        arm_ids = self._all_arm_joint_ids  # precomputed np.array
        raw_qpos = self.configuration.q[arm_ids].copy()

        if smooth and self._prev_arm_qpos is not None and self.ARM_SMOOTHING_ALPHA < 1.0:
            smoothed = (self.ARM_SMOOTHING_ALPHA * raw_qpos
                        + (1.0 - self.ARM_SMOOTHING_ALPHA) * self._prev_arm_qpos)
        else:
            smoothed = raw_qpos

        self._prev_arm_qpos = smoothed.copy()

        # Apply smoothed solution to qpos
        self.data.qpos[arm_ids] = smoothed

        # Set grippers kinematically (after IK, before mj_forward)
        self._set_gripper(grip_right, robot_idx=0)
        self._set_gripper(grip_left, robot_idx=1)

    def _set_gripper(self, gripper_width: float, robot_idx: int):
        """Set gripper for a specific robot (0 = right, 1 = left).

        Uses calibration lookup table to set all gripper joint qpos
        kinematically.  No physics steps needed.
        """
        min_w, max_w = self.gripper_limits
        gripper_width = np.clip(gripper_width, min_w, max_w)

        prefix = f"robot{robot_idx}_"

        open_val = self.gripper_config["open"]
        close_val = self.gripper_config["close"]
        ctrl_val = np.interp(gripper_width, [min_w, max_w], [close_val, open_val])

        if self._gripper_cal_cache is not None:
            cal = self._gripper_cal_cache[robot_idx]
            for adr, qpos_arr in zip(cal["adrs"], cal["qpos"]):
                self.data.qpos[adr] = np.interp(ctrl_val, cal["ctrl"], qpos_arr)
        elif self.robot_name in GRIPPER_KINEMATIC_MAP:
            # Deterministic kinematic mapping — set joint qpos directly.
            # Bimanual XML prefixes joint names with robot{idx}_.
            for joint_name, formula in GRIPPER_KINEMATIC_MAP[self.robot_name]:
                prefixed_joint = prefix + joint_name
                jid = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, prefixed_joint)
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
            for actuator_name in self.gripper_config["actuators"]:
                prefixed_name = prefix + actuator_name
                try:
                    act_id = self.model.actuator(prefixed_name).id
                    val = ctrl_val
                    if "flip" in self.gripper_config and actuator_name in self.gripper_config["flip"]:
                        val = -val
                    self.data.ctrl[act_id] = val
                except Exception:
                    pass

            all_arm_ids = self._arm_joint_ids_0 + self._arm_joint_ids_1
            other_gripper_ids = (self._gripper_joint_ids_1 if robot_idx == 0
                                else self._gripper_joint_ids_0)
            freeze_ids = np.array(all_arm_ids + other_gripper_ids)
            freeze_dof_ids = np.array([self.model.jnt_dofadr[j] for j in freeze_ids])
            freeze_qpos_save = self.data.qpos[freeze_ids].copy()
            self.data.qvel[:] = 0

            for jid, aid in self._arm_joint_to_actuator.items():
                self.data.ctrl[aid] = self.data.qpos[jid]

            for _ in range(self.GRIPPER_SETTLE_STEPS):
                mujoco.mj_step(self.model, self.data)
                self.data.qpos[freeze_ids] = freeze_qpos_save
                self.data.qvel[freeze_dof_ids] = 0

            self.data.qpos[freeze_ids] = freeze_qpos_save
            self.data.qvel[:] = 0

    def _settle_contacts(self):
        """Sync MuJoCo state after IK + gripper setting.

        Cross-robot collisions are permanently disabled via contype/conaffinity
        bit separation (robot0 = bits 0-15 unchanged, robot1 = bits shifted
        left by 16) set in __init__.
        No physics stepping is needed — just run mj_forward to compute
        positions/orientations from the current qpos, then sync the IK
        configuration.  This matches single-arm behavior and preserves IK
        quality exactly.
        """
        mujoco.mj_forward(self.model, self.data)
        self.configuration.update(self.data.qpos)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render(self) -> Tuple[np.ndarray, np.ndarray]:
        """Render RGB and depth."""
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
            cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn,
        )
        mujoco.mjr_render(self.viewport, self.scn, self.ctx)
        mujoco.mjr_readPixels(rgb, depth, self.viewport, self.ctx)

        rgb = np.flipud(rgb)
        depth = np.flipud(depth)

        # Convert NDC depth [0, 1] to linear (metric) depth
        extent = float(self.model.stat.extent)
        near = float(self.model.vis.map.znear) * extent
        far = float(self.model.vis.map.zfar) * extent
        denom = far - depth * (far - near)
        denom = np.where(np.abs(denom) < 1e-10, 1e-10, denom)
        depth_linear = near * far / denom

        rgb_float = rgb.astype(np.float64) / 255.0
        return rgb_float, depth_linear

    def _generate_masks(self, depth: np.ndarray):
        """Generate robot and gripper masks using segmentation rendering.

        ``depth`` is in linear (metric) units but is not used for mask
        generation; segmentation is more reliable.

        Returns:
            (robot_mask, gripper_mask, robot0_mask, robot1_mask)
        """
        return self._render_segmentation_masks()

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

        seg_rgb = np.zeros((self.camera_height, self.camera_width, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(seg_rgb, None, self.viewport, self.ctx)
        seg_rgb = np.flipud(seg_rgb)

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
                continue  # skip world/scene geoms (ground, lights, etc.)
            pixel_mask = seg_ids == scene_idx
            if body_id in self._gripper_body_ids:
                gripper_mask[pixel_mask] = 1
            else:
                robot_mask[pixel_mask] = 1

            # End-effector region masks (gripper + wrist/forearm links)
            if body_id in self._end_body_ids_0:
                end0_mask[pixel_mask] = 1
            if body_id in self._end_body_ids_1:
                end1_mask[pixel_mask] = 1

            # Per-arm masks: use precomputed geom→owner lookup (no body tree walk)
            owner = self._geom_owner[geom_id]
            if owner == 1:
                robot0_mask[pixel_mask] = 1
            elif owner == 2:
                robot1_mask[pixel_mask] = 1

        return robot_mask, gripper_mask, robot0_mask, robot1_mask, end0_mask, end1_mask

    def _render_debug_camera(self, camera_name: str) -> np.ndarray:
        """Render from a debug camera."""
        try:
            cam_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name
            )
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
            cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn,
        )
        mujoco.mjr_render(self.viewport, self.scn, self.ctx)
        mujoco.mjr_readPixels(rgb, None, self.viewport, self.ctx)
        rgb = np.flipud(rgb)
        return rgb.astype(np.float64) / 255.0

    def render_arbitrary(self, width: int, height: int,
                         camera_name: str = None, camera_id: int = -1) -> np.ndarray:
        """Render at arbitrary resolution from a named or indexed camera.

        Returns uint8 RGB array (H, W, 3), already flipped.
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
        mujoco.mjr_readPixels(rgb, None, vp, self.ctx)
        rgb = np.flipud(rgb)
        return rgb

    # ------------------------------------------------------------------
    # History (compat)
    # ------------------------------------------------------------------

    def reset(self):
        self._reset_to_home()
        self.obs_history = deque()
        self._prev_arm_qpos = None  # Clear EMA state for fresh start
