#!/usr/bin/env python3
"""
Reusable mink IK solver for dual-arm aloha-agilex robot.

Wraps mink differential IK into a simple class:
    solver = MinkIKSolver(mjcf_path, robot_pose)
    left_q, right_q, converged = solver.solve(left_eef_7d, right_eef_7d, left_init, right_init)
"""

import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

import mujoco
import mink

# ============================================================
# Constants
# ============================================================

ROBOTWIN_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MJCF_PATH = ROBOTWIN_ROOT / "assets/embodiments/aloha-agilex/mjcf/arx5_dual_arm.xml"

# # Robot pose in world frame: [x, y, z, qw, qx, qy, qz]
# DEFAULT_ROBOT_POSE = [0, -0.65, 0.0, 0.707, 0, 0, 0.707]
_SQRT1_2 = 2 ** -0.5
DEFAULT_ROBOT_POSE = [0, -0.65, 0.0, _SQRT1_2, 0, 0, _SQRT1_2]

# Default joint names (overridden dynamically from MJCF in __init__)
_DEFAULT_LEFT_ARM_JOINTS = [f"fl_joint{i}" for i in range(1, 7)]
_DEFAULT_RIGHT_ARM_JOINTS = [f"fr_joint{i}" for i in range(1, 7)]

# IK parameters
IK_DT = 0.01
IK_MAX_ITERS = 200
IK_POS_THRESHOLD = 1e-4   # 0.1mm convergence
IK_ROT_THRESHOLD = 1e-3   # ~0.06 deg convergence


# ============================================================
# Math utilities
# ============================================================

def quat_to_mat(quat_wxyz):
    """Convert [qw, qx, qy, qz] to 3x3 rotation matrix."""
    w, x, y, z = quat_wxyz
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])


# def mat_to_quat_wxyz(R):
#     """Convert 3x3 rotation matrix to [qw, qx, qy, qz]."""
#     tr = np.trace(R)
#     if tr > 0:
#         s = 2.0 * np.sqrt(tr + 1.0)
#         w = 0.25 * s
#         x = (R[2, 1] - R[1, 2]) / s
#         y = (R[0, 2] - R[2, 0]) / s
#         z = (R[1, 0] - R[0, 1]) / s
#     elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
#         s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
#         w = (R[2, 1] - R[1, 2]) / s
#         x = 0.25 * s
#         y = (R[0, 1] + R[1, 0]) / s
#         z = (R[0, 2] + R[2, 0]) / s
#     elif R[1, 1] > R[2, 2]:
#         s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
#         w = (R[0, 2] - R[2, 0]) / s
#         x = (R[0, 1] + R[1, 0]) / s
#         y = 0.25 * s
#         z = (R[1, 2] + R[2, 1]) / s
#     else:
#         s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
#         w = (R[1, 0] - R[0, 1]) / s
#         x = (R[0, 2] + R[2, 0]) / s
#         y = (R[1, 2] + R[2, 1]) / s
#         z = 0.25 * s
#     q = np.array([w, x, y, z])
#     return q / np.linalg.norm(q)


def mat_to_quat_wxyz(R):
    """Convert 3x3 rotation matrix to [qw, qx, qy, qz]."""
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


# ============================================================
# MinkIKSolver
# ============================================================

class MinkIKSolver:
    """Dual-arm mink IK solver.

    Converts EEF targets (world frame, 7D: pos + quat_wxyz) to joint angles per arm.
    Arm DOF is automatically detected from the MJCF model.
    """

    def __init__(self, mjcf_path=None, robot_pose=None):
        if mjcf_path is None:
            mjcf_path = str(DEFAULT_MJCF_PATH)
        if robot_pose is None:
            robot_pose = DEFAULT_ROBOT_POSE

        # Load MJCF model
        self.model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        self.data = mujoco.MjData(self.model)
        self.configuration = mink.Configuration(self.model)

        # Joint name → qpos index mapping
        self.name_to_qpos = {}
        for i in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            if name:
                self.name_to_qpos[name] = self.model.jnt_qposadr[i]

        # Discover arm joints from MJCF (hinge joints with fl_joint*/fr_joint* pattern)
        self.left_arm_joints = sorted(
            [n for n in self.name_to_qpos if n.startswith("fl_joint") and
             self.model.jnt_type[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] == mujoco.mjtJoint.mjJNT_HINGE],
            key=lambda n: int(n.replace("fl_joint", ""))
        )
        self.right_arm_joints = sorted(
            [n for n in self.name_to_qpos if n.startswith("fr_joint") and
             self.model.jnt_type[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] == mujoco.mjtJoint.mjJNT_HINGE],
            key=lambda n: int(n.replace("fr_joint", ""))
        )
        self.arm_dof = len(self.left_arm_joints)

        # Frame tasks for both TCP sites
        self.left_task = mink.FrameTask(
            frame_name="left_tcp",
            frame_type="site",
            position_cost=1.0,
            orientation_cost=1.0,
            lm_damping=1.0,
        )
        self.right_task = mink.FrameTask(
            frame_name="right_tcp",
            frame_type="site",
            position_cost=1.0,
            orientation_cost=1.0,
            lm_damping=1.0,
        )

        # Configuration limits
        self.limits = [mink.ConfigurationLimit(self.model)]

        # Robot base transform (world → footprint)
        pos = np.array(robot_pose[:3])
        quat = np.array(robot_pose[3:])  # [qw, qx, qy, qz]
        base_T = np.eye(4)
        base_T[:3, :3] = quat_to_mat(quat)
        base_T[:3, 3] = pos
        self.base_T_inv = np.linalg.inv(base_T)

    def _world_to_footprint(self, eef_pos, eef_quat_wxyz):
        """Transform EEF pose from world frame to footprint (MJCF root) frame."""
        T_world = np.eye(4)
        T_world[:3, :3] = quat_to_mat(eef_quat_wxyz)
        T_world[:3, 3] = eef_pos
        T_fp = self.base_T_inv @ T_world
        return T_fp[:3, 3], T_fp[:3, :3]

    def solve(self, left_eef_7d, right_eef_7d, left_qpos_init, right_qpos_init,
              max_iters=IK_MAX_ITERS, pos_threshold=IK_POS_THRESHOLD,
              rot_threshold=IK_ROT_THRESHOLD):
        """Solve IK for both arms.

        Args:
            left_eef_7d: [x, y, z, qw, qx, qy, qz] in world frame
            right_eef_7d: [x, y, z, qw, qx, qy, qz] in world frame
            left_qpos_init: (arm_dof,) initial joint angles for left arm
            right_qpos_init: (arm_dof,) initial joint angles for right arm

        Returns:
            left_qpos: (arm_dof,) solved joint angles
            right_qpos: (arm_dof,) solved joint angles
            converged: bool
        """
        # Transform from world to footprint frame
        left_pos_fp, left_rot_fp = self._world_to_footprint(
            left_eef_7d[:3], left_eef_7d[3:7])
        right_pos_fp, right_rot_fp = self._world_to_footprint(
            right_eef_7d[:3], right_eef_7d[3:7])

        # Build SE3 targets
        left_target = mink.SE3.from_rotation_and_translation(
            rotation=mink.SO3(wxyz=mat_to_quat_wxyz(left_rot_fp)),
            translation=left_pos_fp,
        )
        right_target = mink.SE3.from_rotation_and_translation(
            rotation=mink.SO3(wxyz=mat_to_quat_wxyz(right_rot_fp)),
            translation=right_pos_fp,
        )

        # Initialize configuration from provided qpos
        q = self.configuration.q.copy()
        for jname, val in zip(self.left_arm_joints, left_qpos_init):
            q[self.name_to_qpos[jname]] = val
        for jname, val in zip(self.right_arm_joints, right_qpos_init):
            q[self.name_to_qpos[jname]] = val
        self.configuration.update(q=q)

        # Set targets
        self.left_task.set_target(left_target)
        self.right_task.set_target(right_target)

        tasks = [self.left_task, self.right_task]

        # Iterative IK
        converged = False
        for _ in range(max_iters):
            vel = mink.solve_ik(self.configuration, tasks, IK_DT, solver="daqp",
                                damping=1e-3, limits=self.limits)
            self.configuration.integrate_inplace(vel, IK_DT)

            left_err = self.left_task.compute_error(self.configuration)
            right_err = self.right_task.compute_error(self.configuration)

            if (np.linalg.norm(left_err[:3]) < pos_threshold and
                    np.linalg.norm(right_err[:3]) < pos_threshold and
                    np.linalg.norm(left_err[3:]) < rot_threshold and
                    np.linalg.norm(right_err[3:]) < rot_threshold):
                converged = True
                break

        # Extract solved joint angles
        solved_q = self.configuration.q
        left_qpos = np.array([solved_q[self.name_to_qpos[j]] for j in self.left_arm_joints])
        right_qpos = np.array([solved_q[self.name_to_qpos[j]] for j in self.right_arm_joints])

        return left_qpos, right_qpos, converged


# ============================================================
# MuJoCoFK — Forward Kinematics (qpos → EEF)
# ============================================================

class MuJoCoFK:
    """Compute EEF poses from joint angles using MuJoCo FK (MJCF model).
    Arm DOF is automatically detected from the MJCF model.
    """

    def __init__(self, mjcf_path=None, robot_pose=None):
        if mjcf_path is None:
            mjcf_path = str(DEFAULT_MJCF_PATH)
        if robot_pose is None:
            robot_pose = DEFAULT_ROBOT_POSE

        self.model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        self.data = mujoco.MjData(self.model)

        self.name_to_qpos = {}
        for i in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            if name:
                self.name_to_qpos[name] = self.model.jnt_qposadr[i]

        self.left_arm_joints = sorted(
            [n for n in self.name_to_qpos if n.startswith("fl_joint") and
             self.model.jnt_type[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] == mujoco.mjtJoint.mjJNT_HINGE],
            key=lambda n: int(n.replace("fl_joint", ""))
        )
        self.right_arm_joints = sorted(
            [n for n in self.name_to_qpos if n.startswith("fr_joint") and
             self.model.jnt_type[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] == mujoco.mjtJoint.mjJNT_HINGE],
            key=lambda n: int(n.replace("fr_joint", ""))
        )
        self.arm_dof = len(self.left_arm_joints)

        pos = np.array(robot_pose[:3])
        quat = np.array(robot_pose[3:])
        self.base_T = np.eye(4)
        self.base_T[:3, :3] = quat_to_mat(quat)
        self.base_T[:3, 3] = pos

    def state_to_eef(self, state):
        """
        Variable-DOF qpos → 16D EEF.

        Args:
            state: [left_arm(arm_dof), left_grip(1), right_arm(arm_dof), right_grip(1)]
        Returns:
            (16,) [left_pos(3), left_quat_wxyz(4), left_grip(1),
                   right_pos(3), right_quat_wxyz(4), right_grip(1)]
        """
        d = self.arm_dof
        q = np.zeros(self.model.nq)
        for jname, val in zip(self.left_arm_joints, state[:d]):
            q[self.name_to_qpos[jname]] = val
        for jname, val in zip(self.right_arm_joints, state[d+1:2*d+1]):
            q[self.name_to_qpos[jname]] = val
        self.data.qpos[:] = q
        mujoco.mj_forward(self.model, self.data)

        left_pos_fp = self.data.site('left_tcp').xpos.copy()
        left_rot_fp = self.data.site('left_tcp').xmat.copy().reshape(3, 3)
        right_pos_fp = self.data.site('right_tcp').xpos.copy()
        right_rot_fp = self.data.site('right_tcp').xmat.copy().reshape(3, 3)

        left_T_fp = np.eye(4); left_T_fp[:3, :3] = left_rot_fp; left_T_fp[:3, 3] = left_pos_fp
        left_T_w = self.base_T @ left_T_fp
        right_T_fp = np.eye(4); right_T_fp[:3, :3] = right_rot_fp; right_T_fp[:3, 3] = right_pos_fp
        right_T_w = self.base_T @ right_T_fp

        eef = np.zeros(16, dtype=np.float32)
        eef[:3] = left_T_w[:3, 3]
        eef[3:7] = mat_to_quat_wxyz(left_T_w[:3, :3])
        eef[7] = state[d]
        eef[8:11] = right_T_w[:3, 3]
        eef[11:15] = mat_to_quat_wxyz(right_T_w[:3, :3])
        eef[15] = state[2*d+1]
        return eef
