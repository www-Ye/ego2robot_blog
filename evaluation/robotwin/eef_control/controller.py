"""End-effector action interface for RoboTwin.

RoboTwin drives joints, but a policy that emits end-effector poses can be
evaluated on embodiments with different kinematics without retraining. This
module is the bridge in both directions:

    observation qpos  --MuJoCo FK-->  16D end-effector state  (fed to the policy)
    16D policy action --mink IK--->   qpos                    (fed to RoboTwin)

The 16D layout is::

    [left_pos(3), left_quat_wxyz(4), left_grip(1),
     right_pos(3), right_quat_wxyz(4), right_grip(1)]

Grippers pass through untouched; only the 6-or-7-DOF arm chains are solved.

Usage from a policy adapter::

    from eef_control import EefController

    ctrl = EefController(embodiment="ARX-X5")
    eef_state = ctrl.qpos_to_eef(observation["joint_action"]["vector"])
    qpos = ctrl.eef_to_qpos(model_action_16d)

IK is warm-started from the previous solution, so call ``reset()`` between
episodes or the solver will start from a stale pose.
"""
from __future__ import annotations

import os

import numpy as np

from .mink_ik_solver import MinkIKSolver, MuJoCoFK

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

# Embodiments whose kinematics need a dedicated MJCF, with the base pose their
# MJCF is authored in as [x, y, z, qw, qx, qy, qz]. These three place the base at
# the world origin; anything else falls back to the ARX-X5 model, whose base pose
# is mink_ik_solver.DEFAULT_ROBOT_POSE (RoboTwin's aloha-agilex placement).
# Passing the wrong pose here silently offsets every end-effector by 0.65 m and
# 90 deg, which is invisible in the numbers and fatal to cross-embodiment results.
IDENTITY_POSE = [0, 0, 0, 1, 0, 0, 0]
EMBODIMENT_MJCF = {
    "franka-panda": ("franka_dual_arm.xml", IDENTITY_POSE),
    "ur5-wsg": ("ur5_dual_arm.xml", IDENTITY_POSE),
    "ARX-X5": ("arx5_x5_dual_arm.xml", IDENTITY_POSE),
}
DEFAULT_MJCF = ("arx5_dual_arm.xml", None)

IK_DEFAULTS = {"max_iters": 200, "pos_threshold": 1e-4, "rot_threshold": 1e-3}


def mjcf_for(embodiment: str):
    """Resolve an embodiment to ``(mjcf_path, robot_pose)``."""
    name = os.path.basename(str(embodiment).rstrip("/"))
    mjcf_file, robot_pose = EMBODIMENT_MJCF.get(name, DEFAULT_MJCF)
    path = os.path.join(ASSETS_DIR, mjcf_file)
    if not os.path.exists(path):
        raise FileNotFoundError(f"MJCF model not found for embodiment {name!r}: {path}")
    return path, robot_pose


class EefController:
    def __init__(self, embodiment: str, robot_pose=None, **ik_overrides):
        self.mjcf_path, default_pose = mjcf_for(embodiment)
        if robot_pose is None:
            robot_pose = default_pose
        self.solver = MinkIKSolver(mjcf_path=self.mjcf_path, robot_pose=robot_pose)
        self.fk = MuJoCoFK(mjcf_path=self.mjcf_path, robot_pose=robot_pose)
        self.arm_dof = self.solver.arm_dof
        self.ik_params = {**IK_DEFAULTS, **ik_overrides}

        # A cross-embodiment run briefly reports aloha's 14D qpos while the target
        # robot is still being loaded, so keep a 6-DOF engine to read those frames.
        self._fallback_fk = None
        self.reset()

    def reset(self):
        """Drop the IK warm start. Call this between episodes."""
        self._prev_left_q = None
        self._prev_right_q = None

    @property
    def has_warm_start(self) -> bool:
        return self._prev_left_q is not None

    def seed_warm_start(self, qpos) -> bool:
        """Warm-start IK from the robot's current joints.

        Without this the first solve of an episode starts from the zero pose,
        which for a local iterative solver can land far from the intended branch;
        every later solve warm-starts from the previous one, so that first error
        propagates through the whole episode.
        """
        qpos = np.asarray(qpos, dtype=np.float64).ravel()
        if qpos.shape[0] != self.qpos_dim:
            return False
        d = self.arm_dof
        self._prev_left_q = qpos[:d].copy()
        self._prev_right_q = qpos[d + 1:2 * d + 1].copy()
        return True

    @property
    def qpos_dim(self) -> int:
        return 2 * (self.arm_dof + 1)

    def qpos_to_eef(self, qpos) -> np.ndarray:
        """Forward kinematics: joint observation -> 16D end-effector state."""
        qpos = np.asarray(qpos, dtype=np.float32).ravel()
        if len(qpos) == self.qpos_dim:
            return self.fk.state_to_eef(qpos)
        if len(qpos) == 14 and self.arm_dof != 6:
            if self._fallback_fk is None:
                mjcf_file, robot_pose = DEFAULT_MJCF
                self._fallback_fk = MuJoCoFK(
                    mjcf_path=os.path.join(ASSETS_DIR, mjcf_file), robot_pose=robot_pose
                )
            return self._fallback_fk.state_to_eef(qpos)
        raise ValueError(
            f"qpos has length {len(qpos)}, expected {self.qpos_dim} "
            f"for an arm_dof={self.arm_dof} embodiment"
        )

    def eef_to_qpos(self, action_16d):
        """Inverse kinematics: 16D end-effector action -> qpos.

        Returns ``(qpos, converged)``. A non-converged solve still returns mink's
        best effort rather than aborting the episode, so an unreachable command
        costs one bad step; the flag is exposed so callers can count those
        instead of silently accepting them.
        """
        action = np.asarray(action_16d, dtype=np.float64).ravel()
        if action.shape[0] != 16:
            raise ValueError(f"expected a 16D action, got shape {action.shape}")

        left_q, right_q, converged = self.solver.solve(
            action[:7],
            action[8:15],
            self._prev_left_q if self._prev_left_q is not None else np.zeros(self.arm_dof),
            self._prev_right_q if self._prev_right_q is not None else np.zeros(self.arm_dof),
            **self.ik_params,
        )
        self._prev_left_q = left_q.copy()
        self._prev_right_q = right_q.copy()

        qpos = np.concatenate([left_q, [action[7]], right_q, [action[15]]])
        return qpos.astype(np.float32), converged


def relative_to_absolute(relative_14d, state_16d):
    """Compose a relative end-effector action onto the current pose.

    The relative action is expressed in each arm's own current end-effector frame,
    which is the convention the RoboTwin-EEF policies were trained with::

        relative_14d: [left_pos_rel(3), left_rotvec_rel(3), left_grip(1),
                       right_pos_rel(3), right_rotvec_rel(3), right_grip(1)]
        state_16d:    [left_pos(3), left_quat_wxyz(4), left_grip(1),
                       right_pos(3), right_quat_wxyz(4), right_grip(1)]

    Returns the absolute 16D world-frame action that ``eef_to_qpos`` expects.
    Whatever camera-frame transform and normalisation a policy applies on top of
    this is the policy's own business and lives in its adapter.
    """
    from scipy.spatial.transform import Rotation

    rel = np.asarray(relative_14d, dtype=np.float64).ravel()
    state = np.asarray(state_16d, dtype=np.float64).ravel()
    if rel.shape[0] != 14 or state.shape[0] != 16:
        raise ValueError(f"expected 14D relative and 16D state, got {rel.shape} and {state.shape}")

    out = []
    for rel_off, ref_off in ((0, 0), (7, 8)):
        pos_rel = rel[rel_off:rel_off + 3]
        rot_rel = Rotation.from_rotvec(rel[rel_off + 3:rel_off + 6])
        quat_wxyz = state[ref_off + 3:ref_off + 7]
        rot_ref = Rotation.from_quat(np.concatenate([quat_wxyz[1:], quat_wxyz[:1]]))

        pos_abs = state[ref_off:ref_off + 3] + rot_ref.apply(pos_rel)
        quat_abs_xyzw = (rot_ref * rot_rel).as_quat()
        out.extend([pos_abs,
                    np.concatenate([quat_abs_xyzw[3:], quat_abs_xyzw[:3]]),
                    rel[rel_off + 6:rel_off + 7]])
    return np.concatenate(out).astype(np.float32)
