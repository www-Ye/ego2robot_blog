from dataclasses import dataclass
from typing import Dict, List, Optional, Callable, Any
import numpy as np

hand_side_dict = {
    'left': 0,
    'right': 1,
}

class LazyLoadingMixin:
    """Mixin to provide lazy loading functionality for cached properties."""
    
    def _invalidate_cache(self) -> None:
        """Invalidate all cached properties. Override in subclasses."""
    
    def _get_cached_property(self, cache_attr: str, compute_func: Callable[[], Any]) -> Any:
        """Generic lazy loading for cached properties."""
        if getattr(self, cache_attr) is None:
            setattr(self, cache_attr, compute_func())
        return getattr(self, cache_attr)

@dataclass
class TrainingData:
    """Container for processing results"""
    frame_idx: int
    valid: bool
    action_pos_left: np.ndarray
    action_orixyzw_left: np.ndarray
    action_pos_right: np.ndarray
    action_orixyzw_right: np.ndarray
    action_gripper_left: np.ndarray
    action_gripper_right: np.ndarray
    gripper_width_left: np.ndarray
    gripper_width_right: np.ndarray

    # --- Actual simulation states ---
    actual_pos_left: np.ndarray
    actual_orixyzw_left: np.ndarray
    actual_joints_left: np.ndarray
    actual_gripper_left: np.ndarray
    base_pos_left: np.ndarray
    base_ori_left: np.ndarray
    tracking_error_left: float

    actual_pos_right: np.ndarray
    actual_orixyzw_right: np.ndarray
    actual_joints_right: np.ndarray
    actual_gripper_right: np.ndarray
    base_pos_right: np.ndarray
    base_ori_right: np.ndarray
    tracking_error_right: float

    # --- Per-hand validity (hand detection + IK) ---
    valid_left: bool = True
    valid_right: bool = True

    # --- overlap / coverage ---
    overlap_ratio: float = 0.0
    coverage: float = 0.0


class TrainingDataSequence(LazyLoadingMixin):
    """Container for a sequence of training data"""
    def __init__(self):
        self.frames: List[TrainingData] = []
        self.metadata: Dict = {}

        self._frame_indices: Optional[np.ndarray] = None
        self._valid: Optional[np.ndarray] = None
        self._valid_left: Optional[np.ndarray] = None
        self._valid_right: Optional[np.ndarray] = None
        self._overlap_ratio: Optional[np.ndarray] = None
        self._coverage: Optional[np.ndarray] = None
        self._action_pos_left: Optional[np.ndarray] = None
        self._action_orixyzw_left: Optional[np.ndarray] = None
        self._action_pos_right: Optional[np.ndarray] = None
        self._action_orixyzw_right: Optional[np.ndarray] = None
        self._action_gripper_left: Optional[np.ndarray] = None
        self._action_gripper_right: Optional[np.ndarray] = None
        self._gripper_width_left: Optional[np.ndarray] = None
        self._gripper_width_right: Optional[np.ndarray] = None

        # --- Actual-state and base-pose caches ---
        self._actual_pos_left: Optional[np.ndarray] = None
        self._actual_orixyzw_left: Optional[np.ndarray] = None
        self._actual_joints_left: Optional[np.ndarray] = None
        self._actual_gripper_left: Optional[np.ndarray] = None
        self._base_pos_left: Optional[np.ndarray] = None
        self._base_ori_left: Optional[np.ndarray] = None
        self._tracking_error_left: Optional[np.ndarray] = None

        self._actual_pos_right: Optional[np.ndarray] = None
        self._actual_orixyzw_right: Optional[np.ndarray] = None
        self._actual_joints_right: Optional[np.ndarray] = None
        self._actual_gripper_right: Optional[np.ndarray] = None
        self._base_pos_right: Optional[np.ndarray] = None
        self._base_ori_right: Optional[np.ndarray] = None
        self._tracking_error_right: Optional[np.ndarray] = None
    
    def add_frame(self, frame: TrainingData) -> None:
        """Add a frame to the sequence and invalidate cached properties."""
        self.frames.append(frame)
        self._invalidate_cache()

    def save(self, path: str) -> None:
        """Save the sequence to disk in both frame-wise and sequence-wise formats"""
        
        sequence_data = {
            'frame_indices': self.frame_indices,
            'valid': self.valid,
            'action_pos_left': self.action_pos_left,
            'action_orixyzw_left': self.action_orixyzw_left,
            'action_pos_right': self.action_pos_right,
            'action_orixyzw_right': self.action_orixyzw_right,
            'action_gripper_left': self.action_gripper_left,
            'action_gripper_right': self.action_gripper_right,
            'gripper_width_left': self.gripper_width_left,
            'gripper_width_right': self.gripper_width_right,

            # --- Saved fields ---
            'actual_pos_left': self.actual_pos_left,
            'actual_orixyzw_left': self.actual_orixyzw_left,
            'actual_joints_left': self.actual_joints_left,
            'actual_gripper_left': self.actual_gripper_left,
            'base_pos_left': self.base_pos_left,
            'base_ori_left': self.base_ori_left,
            'tracking_error_left': self.tracking_error_left,

            'actual_pos_right': self.actual_pos_right,
            'actual_orixyzw_right': self.actual_orixyzw_right,
            'actual_joints_right': self.actual_joints_right,
            'actual_gripper_right': self.actual_gripper_right,
            'base_pos_right': self.base_pos_right,
            'base_ori_right': self.base_ori_right,
            'tracking_error_right': self.tracking_error_right,

            # --- Per-hand validity ---
            'valid_left': self.valid_left,
            'valid_right': self.valid_right,

            # --- overlap / coverage ---
            'overlap_ratio': self.overlap_ratio,
            'coverage': self.coverage,
        }
        
        np.savez_compressed(
            path,
            **sequence_data
        )

    @property
    def frame_indices(self) -> np.ndarray:
        """Lazy loading of all frame indices"""
        return self._get_cached_property(
            '_frame_indices',
            lambda: np.arange(len(self.frames))
        )
    
    @property
    def valid(self) -> np.ndarray:
        """Lazy loading of all valid flags"""
        return self._get_cached_property(
            '_valid',
            lambda: np.stack([f.valid for f in self.frames])
        )

    @property
    def valid_left(self) -> np.ndarray:
        return self._get_cached_property(
            '_valid_left',
            lambda: np.stack([f.valid_left for f in self.frames])
        )

    @property
    def valid_right(self) -> np.ndarray:
        return self._get_cached_property(
            '_valid_right',
            lambda: np.stack([f.valid_right for f in self.frames])
        )

    @property
    def overlap_ratio(self) -> np.ndarray:
        return self._get_cached_property(
            '_overlap_ratio',
            lambda: np.array([f.overlap_ratio for f in self.frames])
        )

    @property
    def coverage(self) -> np.ndarray:
        return self._get_cached_property(
            '_coverage',
            lambda: np.array([f.coverage for f in self.frames])
        )
    
    @property
    def action_pos_left(self) -> np.ndarray:
        """Lazy loading of all action positions"""
        return self._get_cached_property(
            '_action_pos_left',
            lambda: np.stack([f.action_pos_left for f in self.frames])
        )
    
    @property
    def action_orixyzw_left(self) -> np.ndarray:
        """Lazy loading of all action orientations"""
        return self._get_cached_property(
            '_action_orixyzw_left',
            lambda: np.stack([f.action_orixyzw_left for f in self.frames])
        )
    
    @property
    def action_pos_right(self) -> np.ndarray:
        """Lazy loading of all action positions"""
        return self._get_cached_property(
            '_action_pos_right',
            lambda: np.stack([f.action_pos_right for f in self.frames])
        )
    
    @property
    def action_orixyzw_right(self) -> np.ndarray:
        """Lazy loading of all action orientations"""
        return self._get_cached_property(
            '_action_orixyzw_right',
            lambda: np.stack([f.action_orixyzw_right for f in self.frames])
        )
    
    @property
    def action_gripper_left(self) -> np.ndarray:
        """Lazy loading of all action gripper distances"""
        return self._get_cached_property(
            '_action_gripper_left',
            lambda: np.stack([f.action_gripper_left for f in self.frames])
        )
    
    @property
    def action_gripper_right(self) -> np.ndarray:
        """Lazy loading of all action gripper distances"""
        return self._get_cached_property(
            '_action_gripper_right',
            lambda: np.stack([f.action_gripper_right for f in self.frames])
        )
    
    @property
    def gripper_width_left(self) -> np.ndarray:
        """Lazy loading of all gripper widths"""
        return self._get_cached_property(
            '_gripper_width_left',
            lambda: np.stack([f.gripper_width_left for f in self.frames])
        )
    
    @property
    def gripper_width_right(self) -> np.ndarray:
        """Lazy loading of all gripper widths"""
        return self._get_cached_property(
            '_gripper_width_right',
            lambda: np.stack([f.gripper_width_right for f in self.frames])
        )
    
    # ================= Left-side properties =================
    @property
    def actual_pos_left(self) -> np.ndarray:
        return self._get_cached_property('_actual_pos_left', lambda: np.stack([f.actual_pos_left for f in self.frames]))

    @property
    def actual_orixyzw_left(self) -> np.ndarray:
        return self._get_cached_property('_actual_orixyzw_left', lambda: np.stack([f.actual_orixyzw_left for f in self.frames]))

    @property
    def actual_joints_left(self) -> np.ndarray:
        return self._get_cached_property('_actual_joints_left', lambda: np.stack([f.actual_joints_left for f in self.frames]))

    @property
    def actual_gripper_left(self) -> np.ndarray:
        return self._get_cached_property('_actual_gripper_left', lambda: np.stack([f.actual_gripper_left for f in self.frames]))

    @property
    def base_pos_left(self) -> np.ndarray:
        return self._get_cached_property('_base_pos_left', lambda: np.stack([f.base_pos_left for f in self.frames]))

    @property
    def base_ori_left(self) -> np.ndarray:
        return self._get_cached_property('_base_ori_left', lambda: np.stack([f.base_ori_left for f in self.frames]))

    @property
    def tracking_error_left(self) -> np.ndarray:
        return self._get_cached_property('_tracking_error_left', lambda: np.stack([f.tracking_error_left for f in self.frames]))

    # ================= Right-side properties =================
    @property
    def actual_pos_right(self) -> np.ndarray:
        return self._get_cached_property('_actual_pos_right', lambda: np.stack([f.actual_pos_right for f in self.frames]))

    @property
    def actual_orixyzw_right(self) -> np.ndarray:
        return self._get_cached_property('_actual_orixyzw_right', lambda: np.stack([f.actual_orixyzw_right for f in self.frames]))

    @property
    def actual_joints_right(self) -> np.ndarray:
        return self._get_cached_property('_actual_joints_right', lambda: np.stack([f.actual_joints_right for f in self.frames]))

    @property
    def actual_gripper_right(self) -> np.ndarray:
        return self._get_cached_property('_actual_gripper_right', lambda: np.stack([f.actual_gripper_right for f in self.frames]))

    @property
    def base_pos_right(self) -> np.ndarray:
        return self._get_cached_property('_base_pos_right', lambda: np.stack([f.base_pos_right for f in self.frames]))

    @property
    def base_ori_right(self) -> np.ndarray:
        return self._get_cached_property('_base_ori_right', lambda: np.stack([f.base_ori_right for f in self.frames]))

    @property
    def tracking_error_right(self) -> np.ndarray:
        return self._get_cached_property('_tracking_error_right', lambda: np.stack([f.tracking_error_right for f in self.frames]))
    
    def _invalidate_cache(self):
        """Invalidate all cached properties."""
        self._frame_indices = None
        self._valid = None
        self._action_pos_left = None
        self._action_orixyzw_left = None
        self._action_pos_right = None
        self._action_orixyzw_right = None
        self._action_gripper_left = None
        self._action_gripper_right = None
        self._gripper_width_left = None
        self._gripper_width_right = None

        # --- Clear invalid entries ---
        self._actual_pos_left = None
        self._actual_orixyzw_left = None
        self._actual_joints_left = None
        self._actual_gripper_left = None
        self._base_pos_left = None
        self._base_ori_left = None
        self._tracking_error_left = None

        self._actual_pos_right = None
        self._actual_orixyzw_right = None
        self._actual_joints_right = None
        self._actual_gripper_right = None
        self._base_pos_right = None
        self._base_ori_right = None
        self._tracking_error_right = None

    @classmethod
    def load(cls, path: str) -> 'TrainingDataSequence':
        """Load a sequence from disk"""
        data = np.load(path, allow_pickle=True)
        sequence = cls()

        sequence._frame_indices = data['frame_indices']
        sequence._valid = data['valid']
        sequence._action_pos_left = data['action_pos_left']
        sequence._action_orixyzw_left = data['action_orixyzw_left']
        sequence._action_pos_right = data['action_pos_right']
        sequence._action_orixyzw_right = data['action_orixyzw_right']
        sequence._action_gripper_left = data['action_gripper_left']
        sequence._action_gripper_right = data['action_gripper_right']
        sequence._gripper_width_left = data['gripper_width_left']
        sequence._gripper_width_right = data['gripper_width_right']

        # --- Loaded fields ---
        sequence._actual_pos_left = data['actual_pos_left']
        sequence._actual_orixyzw_left = data['actual_orixyzw_left']
        sequence._actual_joints_left = data['actual_joints_left']
        sequence._actual_gripper_left = data['actual_gripper_left']
        sequence._base_pos_left = data['base_pos_left']
        sequence._base_ori_left = data['base_ori_left']
        sequence._tracking_error_left = data['tracking_error_left']

        sequence._actual_pos_right = data['actual_pos_right']
        sequence._actual_orixyzw_right = data['actual_orixyzw_right']
        sequence._actual_joints_right = data['actual_joints_right']
        sequence._actual_gripper_right = data['actual_gripper_right']
        sequence._base_pos_right = data['base_pos_right']
        sequence._base_ori_right = data['base_ori_right']
        sequence._tracking_error_right = data['tracking_error_right']

        return sequence

@dataclass
class HandFrame:
    """Data structure for a single frame of hand data"""
    frame_idx: int
    hand_detected: bool
    img_rgb: np.ndarray
    img_hamer: np.ndarray
    kpts_2d: np.ndarray  # shape: (N, 2)
    kpts_3d: np.ndarray  # shape: (N, 3)


class HandSequence(LazyLoadingMixin):
    """Container for a sequence of hand data"""
    def __init__(self):
        self.frames: List[HandFrame] = []
        self.metadata: Dict = {}

        self._frame_indices: Optional[np.ndarray] = None
        self._hand_detected: Optional[np.ndarray] = None
        self._img_rgb: Optional[np.ndarray] = None
        self._img_hamer: Optional[np.ndarray] = None
        self._kpts_2d: Optional[np.ndarray] = None
        self._kpts_3d: Optional[np.ndarray] = None
    
    def add_frame(self, frame: HandFrame) -> None:
        """Add a frame to the sequence and invalidate cached properties."""
        self.frames.append(frame)
        self._invalidate_cache()
    
    def save(self, path: str) -> None:
        """Save the sequence to disk in both frame-wise and sequence-wise formats"""
        sequence_data = {
            'hand_detected': self.hand_detected,
            'kpts_2d': self.kpts_2d,
            'kpts_3d': self.kpts_3d,
            'frame_indices': self.frame_indices,
        }
        
        np.savez_compressed(
            path,
            **sequence_data
        )

    @property
    def frame_indices(self) -> np.ndarray:
        """Lazy loading of all frame indices"""
        return self._get_cached_property(
            '_frame_indices',
            lambda: np.arange(len(self.frames))
        )

    @property
    def hand_detected(self) -> np.ndarray:
        """Lazy loading of all hand detection flags"""
        return self._get_cached_property(
            '_hand_detected',
            lambda: np.stack([f.hand_detected for f in self.frames])
        )
    
    @property
    @property
    def kpts_2d(self) -> np.ndarray:
        """Lazy loading of all 2D keypoints"""
        return self._get_cached_property(
            '_kpts_2d',
            lambda: np.stack([f.kpts_2d for f in self.frames])
        )
    
    @property
    def kpts_3d(self) -> np.ndarray:
        """Lazy loading of all 3D keypoints"""
        return self._get_cached_property(
            '_kpts_3d',
            lambda: np.stack([f.kpts_3d for f in self.frames])
        )
    
    @classmethod
    def load(cls, path: str) -> 'HandSequence':
        """Load a sequence from disk"""
        data = np.load(path, allow_pickle=True)
        sequence = cls()
        
        # Load pre-computed sequence-wise data
        sequence._frame_indices = data['frame_indices']
        sequence._hand_detected = data['hand_detected']
        sequence._kpts_2d = data['kpts_2d']
        sequence._kpts_3d = data['kpts_3d']
    
        return sequence

    def _invalidate_cache(self):
        """Invalidate all cached properties."""
        self._frame_indices = None
        self._hand_detected = None
        self._img_rgb = None
        self._img_hamer = None
        self._kpts_2d = None
        self._kpts_3d = None