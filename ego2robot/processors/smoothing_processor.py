"""
Trajectory Smoothing Processor Module

This module does trajectory smoothing for end-effector positions, orientations, and gripper states
extracted from human demonstrations.

Processing Pipeline:
1. Load processed action data from previous pipeline stages
2. Apply Gaussian Process smoothing to 3D position trajectories
3. Apply SLERP-based smoothing to rotation matrix trajectories
4. Apply Gaussian Process smoothing to gripper distance trajectories
5. Save smoothed trajectories for robot execution
"""

import os
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")
warnings.filterwarnings("ignore", message=".*lbfgs failed to converge.*")
warnings.filterwarnings("ignore", message=".*close to the specified.*bound.*")

from typing import Optional
import argparse
import numpy as np
import cv2
import logging
from scipy.spatial.transform import Rotation, Slerp

from ego2robot.processors.base_processor import BaseProcessor
from ego2robot.processors.paths import Paths

logger = logging.getLogger(__name__)

def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """
    Generate a centered Gaussian kernel for local smoothing operations.
    
    Args:
        size: Size of the kernel (should be odd for proper centering)
        sigma: Standard deviation of the Gaussian distribution
        
    Returns:
        Normalized Gaussian kernel array
        
    Raises:
        ValueError: If size is not positive
    """
    if size <= 0:
        raise ValueError("Kernel size must be positive")
    
    x = np.arange(size) - size // 2
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    return kernel / kernel.sum()

class SmoothingProcessor(BaseProcessor): 
    """
    This processor takes raw trajectory data extracted from human demonstrations
    and applies smoothing techniques to create executable robot trajectories. 

    Attributes:
        bimanual_setup (str): Configuration mode ("single_arm" or bimanual type)
        target_hand (str): Target hand for single-arm processing ("left" or "right")
    """
    @staticmethod
    def check_exists(data_sub_folder: str, cfg=None) -> bool:
        if cfg is None:
            return False
        root = cfg.get("processed_data_root_dir", ".")
        demo_name = cfg.get("demo_name", "")
        bimanual_setup = cfg.get("bimanual_setup", "shoulders")
        save = os.path.join(root, demo_name, str(data_sub_folder), "smoothing_processor")
        return (
            os.path.exists(os.path.join(save, f"smoothed_actions_left_{bimanual_setup}.npz"))
            and os.path.exists(os.path.join(save, f"smoothed_actions_right_{bimanual_setup}.npz"))
        )

    def __init__(self, args: argparse.Namespace) -> None:
        """
        Initialize the smoothing processor with configuration parameters.
        
        Args:
            args: Command line arguments containing smoothing configuration
                 including bimanual setup and target hand specification
        """
        super().__init__(args)

    def process_one_demo(self, data_sub_folder: str) -> None:
        """
        Process and smooth trajectories for a single demonstration.
        
        Args:
            data_sub_folder: Path to demonstration data folder containing
                           processed action trajectories from previous stages
        """
        save_folder = self.get_save_folder(data_sub_folder)
        paths = self.get_paths(save_folder)

        # ==================== Load extrinsics ====================
        self.per_frame_extrinsics = self._load_per_frame_extrinsics(paths)
        # ========================================================

        # Handle single-arm processing mode
        if self.bimanual_setup == "single_arm":
            self._process_single_arm_demo(paths)
        else:
            self._process_bimanual_demo(paths)

    def _process_single_arm_demo(self, paths: Paths) -> None:
        """
        Process single-arm demonstration data.
        
        Args:
            paths: Paths object containing file locations
        """
        # Load action data for target hand
        actions_path = self._get_actions_path(paths)
        actions = np.load(actions_path, allow_pickle=True)

        raw_ee_pts = actions["ee_pts"]
        raw_ee_oris = actions["ee_oris"]
        raw_ee_widths = actions["ee_widths"]
        union_indices = actions["union_indices"] if "union_indices" in actions else None

        # Apply Gaussian process smoothing to positions
        smoothed_ee_pts = self.gaussian_process_smoothing(raw_ee_pts)
        
        if self.constrained_hand:
            smoothed_ee_oris = self.gaussian_slerp_smoothing(raw_ee_oris, sigma=10.0, kernel_size=41)
        else:
            smoothed_ee_oris = self.gaussian_slerp_smoothing(raw_ee_oris, sigma=10.0)
            
        smoothed_ee_widths = self.gaussian_process_smoothing(raw_ee_widths)
        
        # Save results based on target hand
        if self.target_hand == "left":
            self._save_results(paths, smoothed_ee_pts_left=smoothed_ee_pts, 
                             smoothed_ee_oris_left=smoothed_ee_oris, 
                             smoothed_ee_widths_left=smoothed_ee_widths)
        else:
            self._save_results(paths, smoothed_ee_pts_right=smoothed_ee_pts, 
                             smoothed_ee_oris_right=smoothed_ee_oris, 
                             smoothed_ee_widths_right=smoothed_ee_widths)
            
        # ==================== Visualisation ====================
        viz_extrinsics = self.per_frame_extrinsics
        if viz_extrinsics is None and hasattr(self, 'T_cam2robot'):
            R_c2w = self.T_cam2robot[:3, :3]
            t_c2w = self.T_cam2robot[:3, 3]
            R_w2c = R_c2w.T
            t_w2c = -R_w2c @ t_c2w
            cap = cv2.VideoCapture(str(paths.video_left))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            viz_extrinsics = {
                'R_w2c': np.tile(R_w2c, (n, 1, 1)),
                't_w2c': np.tile(t_w2c, (n, 1)),
            }
        if viz_extrinsics is not None and union_indices is not None:
            K, _ = self._load_camera_intrinsics(paths)
            if K is not None:
                hand = self.target_hand

                raw_group = {hand: {
                    "ee_pts": raw_ee_pts,
                    "ee_oris": raw_ee_oris,
                    "ee_widths": raw_ee_widths,
                }}
                smooth_group = {hand: {
                    "ee_pts": smoothed_ee_pts,
                    "ee_oris": smoothed_ee_oris,
                    "ee_widths": smoothed_ee_widths,
                }}

                # Prefer per-frame extrinsics so jaw_pts share the true world
                # frame with ee_pts on moving-camera datasets (vitra/egoverse).
                hd_path = getattr(paths, f"hand_data_{hand}", None)
                if hd_path and os.path.exists(str(hd_path)):
                    hd = np.load(str(hd_path), allow_pickle=True)
                    kpts_cf = hd['kpts_3d']
                    kpts_rf = None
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
                    if kpts_rf is not None:
                        jaw = np.stack([kpts_rf[:, 4], kpts_rf[:, 8]], axis=1)
                        raw_group[hand]["jaw_pts"] = jaw
                        smooth_group[hand]["jaw_pts"] = jaw

                output_path = os.path.join(
                    str(paths.smoothing_processor), "video_smoothing_overlay.mp4")

                self.visualize_eef_overlay(
                    video_path=str(paths.video_left),
                    output_path=output_path,
                    K=K,
                    extrinsics=viz_extrinsics,
                    union_indices=union_indices,
                    data_groups=[raw_group, smooth_group],
                    group_labels=["RAW", "SMOOTHED"],
                    sequences=None,
                )
        # ======================================================

    def _process_bimanual_demo(self, paths: Paths) -> None:
        """
        Process bimanual demonstration data.
        
        Args:
            paths: Paths object containing file locations
        """
        # Load data for both hands
        actions_left_path = str(paths.actions_left).split(".npz")[0] + f"_{self.bimanual_setup}.npz"
        actions_right_path = str(paths.actions_right).split(".npz")[0] + f"_{self.bimanual_setup}.npz"
        actions_left = np.load(actions_left_path, allow_pickle=True)
        actions_right = np.load(actions_right_path, allow_pickle=True)

        # Keep the raw data for before/after visualisation
        raw_left = {
            "ee_pts": actions_left["ee_pts"],
            "ee_oris": actions_left["ee_oris"],
            "ee_widths": actions_left["ee_widths"],
        }
        raw_right = {
            "ee_pts": actions_right["ee_pts"],
            "ee_oris": actions_right["ee_oris"],
            "ee_widths": actions_right["ee_widths"],
        }
        union_indices = actions_left["union_indices"] if "union_indices" in actions_left else None

        # Apply position smoothing on the cleaned data
        smoothed_ee_pts_left = self.gaussian_process_smoothing(raw_left["ee_pts"])
        smoothed_ee_pts_right = self.gaussian_process_smoothing(raw_right["ee_pts"])

        # Apply rotation smoothing (SLERP) on the cleaned data
        smoothed_ee_oris_left = self.gaussian_slerp_smoothing(
            raw_left["ee_oris"], sigma=10.0, kernel_size=21
        )
        smoothed_ee_oris_right = self.gaussian_slerp_smoothing(
            raw_right["ee_oris"], sigma=10.0, kernel_size=21
        )

        # Apply gripper distance smoothing
        smoothed_ee_widths_left = self.gaussian_process_smoothing(raw_left["ee_widths"])
        smoothed_ee_widths_right = self.gaussian_process_smoothing(raw_right["ee_widths"])

        # Save all smoothed trajectories
        self._save_results(paths, smoothed_ee_pts_left, smoothed_ee_oris_left, smoothed_ee_widths_left, 
                           smoothed_ee_pts_right, smoothed_ee_oris_right, smoothed_ee_widths_right)
        
        # ==================== Visualisation ====================
        viz_extrinsics = self.per_frame_extrinsics
        if viz_extrinsics is None and hasattr(self, 'T_cam2robot'):
            R_c2w = self.T_cam2robot[:3, :3]
            t_c2w = self.T_cam2robot[:3, 3]
            R_w2c = R_c2w.T
            t_w2c = -R_w2c @ t_c2w
            cap = cv2.VideoCapture(str(paths.video_left))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            viz_extrinsics = {
                'R_w2c': np.tile(R_w2c, (n, 1, 1)),
                't_w2c': np.tile(t_w2c, (n, 1)),
            }
        if viz_extrinsics is not None and union_indices is not None:
            K, _ = self._load_camera_intrinsics(paths)
            if K is not None:
                raw_group = {
                    "left": raw_left,
                    "right": raw_right,
                }
                smooth_group = {
                    "left": {
                        "ee_pts": smoothed_ee_pts_left,
                        "ee_oris": smoothed_ee_oris_left,
                        "ee_widths": smoothed_ee_widths_left,
                    },
                    "right": {
                        "ee_pts": smoothed_ee_pts_right,
                        "ee_oris": smoothed_ee_oris_right,
                        "ee_widths": smoothed_ee_widths_right,
                    },
                }

                # Prefer per-frame extrinsics so jaw_pts share the true world
                # frame with ee_pts on moving-camera datasets.
                for side in ("left", "right"):
                    hd_path = getattr(paths, f"hand_data_{side}", None)
                    if not (hd_path and os.path.exists(str(hd_path))):
                        continue
                    hd = np.load(str(hd_path), allow_pickle=True)
                    kpts_cf = hd['kpts_3d']
                    kpts_rf = None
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
                    if kpts_rf is not None:
                        jaw = np.stack([kpts_rf[:, 4], kpts_rf[:, 8]], axis=1)
                        raw_group[side]["jaw_pts"] = jaw
                        smooth_group[side]["jaw_pts"] = jaw

                output_path = os.path.join(
                    str(paths.smoothing_processor), "video_smoothing_overlay.mp4")

                self.visualize_eef_overlay(
                    video_path=str(paths.video_left),
                    output_path=output_path,
                    K=K,
                    extrinsics=viz_extrinsics,
                    union_indices=union_indices,
                    data_groups=[raw_group, smooth_group],
                    group_labels=["RAW", "SMOOTHED"],
                    sequences=None,
                )
        # ======================================================

    def _get_actions_path(self, paths: Paths) -> str:
        """
        Get the appropriate actions file path based on target hand.
        
        Args:
            paths: Paths object containing file locations
            
        Returns:
            Path to the actions file for the target hand
        """
        if self.target_hand == "left":
            base_path = str(paths.actions_left)
        else:
            base_path = str(paths.actions_right)
        return base_path.split(".npz")[0] + f"_{self.bimanual_setup}.npz"

    def _save_results(self, paths: Paths, smoothed_ee_pts_left: Optional[np.ndarray] = None, 
                      smoothed_ee_oris_left: Optional[np.ndarray] = None, 
                      smoothed_ee_widths_left: Optional[np.ndarray] = None, 
                      smoothed_ee_pts_right: Optional[np.ndarray] = None, 
                      smoothed_ee_oris_right: Optional[np.ndarray] = None, 
                      smoothed_ee_widths_right: Optional[np.ndarray] = None) -> None:
        """
        Save smoothed trajectory results to disk.
        
        Args:
            paths: Paths object containing output file locations
            smoothed_ee_pts_left: Smoothed left hand position trajectory
            smoothed_ee_oris_left: Smoothed left hand orientation trajectory
            smoothed_ee_widths_left: Smoothed left hand gripper trajectory
            smoothed_ee_pts_right: Smoothed right hand position trajectory
            smoothed_ee_oris_right: Smoothed right hand orientation trajectory
            smoothed_ee_widths_right: Smoothed right hand gripper trajectory
        """
        # Create output directory
        os.makedirs(paths.smoothing_processor, exist_ok=True)
        
        # Save left hand trajectories if provided
        if smoothed_ee_pts_left is not None:
            smoothed_actions_left_path = str(paths.smoothed_actions_left).split(".npz")[0] + f"_{self.bimanual_setup}.npz"
            np.savez(smoothed_actions_left_path, 
                    ee_pts=smoothed_ee_pts_left, 
                    ee_oris=smoothed_ee_oris_left, 
                    ee_widths=smoothed_ee_widths_left)
        
        # Save right hand trajectories if provided
        if smoothed_ee_pts_right is not None:
            smoothed_actions_right_path = str(paths.smoothed_actions_right).split(".npz")[0] + f"_{self.bimanual_setup}.npz"
            np.savez(smoothed_actions_right_path, 
                    ee_pts=smoothed_ee_pts_right, 
                    ee_oris=smoothed_ee_oris_right, 
                    ee_widths=smoothed_ee_widths_right)

    @staticmethod
    def gaussian_slerp_smoothing(rot_mats: np.ndarray, sigma: float = 2, kernel_size: int = 9) -> np.ndarray:
        """
        Apply Gaussian-weighted SLERP smoothing to rotation matrices.
        
        Args:
            rot_mats: Array of rotation matrices to smooth, shape (N, 3, 3)
            sigma: Standard deviation for Gaussian kernel
            kernel_size: Size of the smoothing kernel (should be odd)
            
        Returns:
            Array of smoothed rotation matrices, shape (N, 3, 3)
            
        Raises:
            ValueError: If kernel_size is not odd
        """
        if kernel_size % 2 != 1:
            raise ValueError("Kernel size must be odd for proper centering")
            
        half_k = kernel_size // 2
        N = len(rot_mats)

        # Step 1: Convert rotation matrices to quaternions for interpolation
        quats = Rotation.from_matrix(rot_mats).as_quat()

        # Step 2: Apply hemisphere correction to ensure quaternion continuity
        quats_fixed = [quats[0]]
        for i in range(1, N):
            q = quats[i]
            # Choose quaternion hemisphere that minimizes distance to previous quaternion
            if np.dot(q, quats_fixed[-1]) < 0:
                q = -q
            quats_fixed.append(q)
        quats_fixed = np.array(quats_fixed)

        # ======================================
            
        # Re-normalise after filtering to keep unit quaternions
        norms = np.linalg.norm(quats_fixed, axis=1, keepdims=True)
        quats_fixed = quats_fixed / np.clip(norms, 1e-10, None)
        # ======================================

        # Step 3: Prepare normalized Gaussian weights for local smoothing
        weights = gaussian_kernel(kernel_size, sigma)

        # Step 4: Apply weighted SLERP averaging for each time point
        smoothed_rots = []
        for i in range(N):
            # Define local neighborhood around current time point
            start = max(0, i - half_k)
            end = min(N, i + half_k + 1)

            # Extract local quaternions and corresponding weights
            local_quats = quats_fixed[start:end]
            local_weights = weights[half_k - (i - start): half_k + (end - i)]

            # Normalize weights for current neighborhood
            local_weights /= local_weights.sum()

            # Initialize weighted average with first quaternion
            q_avg = local_quats[0]
            r_avg = Rotation.from_quat(q_avg)

            # Iteratively apply weighted SLERP interpolation
            for j in range(1, len(local_quats)):
                r_next = Rotation.from_quat(local_quats[j])
                # Use SLERP with weight proportional to current quaternion's contribution
                r_avg = Slerp([0, 1], Rotation.concatenate([r_avg, r_next]))([local_weights[j] / (local_weights[:j+1].sum())])[0]

            smoothed_rots.append(r_avg.as_matrix())

        result = np.stack(smoothed_rots)

        return result

    @staticmethod
    def gaussian_process_smoothing(pts: np.ndarray) -> np.ndarray:
        """
        Apply Gaussian process smoothing to trajectory points.
        
        Args:
            pts: Trajectory points to smooth, shape (N,) for 1D or (N, D) for multi-dimensional
            
        Returns:
            Smoothed trajectory points with same shape as input

        Raises:
            ValueError: If pts is empty
        """
        if len(pts) == 0:
            raise ValueError("Cannot smooth empty trajectory")

        from scipy.signal import savgol_filter

        n = len(pts)
        # Window must be odd and <= n; polyorder < window
        window = min(21, n if n % 2 == 1 else n - 1)
        if window < 5:
            return pts  # too short to smooth
        polyorder = min(3, window - 1)

        if pts.ndim == 1:
            return savgol_filter(pts, window, polyorder, mode='nearest')

        return np.column_stack([
            savgol_filter(pts[:, i], window, polyorder, mode='nearest')
            for i in range(pts.shape[1])
        ])
