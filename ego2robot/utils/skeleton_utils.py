"""Shared helpers for 2D skeleton projection & drawing (MANO 21 joints).

Used by data_sources/{vitra,egodex,...}_helpers.py so we don't repeat the
same short helpers per dataset.
"""
import cv2
import numpy as np


# MANO 21-joint connectivity (parent → child edges)
MANO_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb / Index (chain 1)
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index / Middle
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle / Ring
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring / Pinky
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky / Thumb (chain 5)
]


def project_points_cam(pts_3d: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Project 3D points (N, 3) in camera frame to 2D pixels (N, 2)."""
    p = (K @ pts_3d.T).T
    return p[:, :2] / p[:, 2:3]


def draw_skeleton_2d(img: np.ndarray, kpts_2d: np.ndarray,
                     color=(0, 255, 0), thickness: int = 1) -> None:
    """Draw MANO 21-joint skeleton on image in-place. kpts_2d: (21, 2)."""
    for i, j in MANO_EDGES:
        pt1 = tuple(kpts_2d[i].astype(int))
        pt2 = tuple(kpts_2d[j].astype(int))
        cv2.line(img, pt1, pt2, color, thickness, cv2.LINE_AA)
    for pt in kpts_2d:
        cv2.circle(img, tuple(pt.astype(int)), 2, color, -1)
