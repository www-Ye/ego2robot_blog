"""Hand-skeleton utilities used by action_processor."""

from typing import Dict

import numpy as np


def get_list_finger_pts_from_skeleton(skeleton_pts: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Organize hand skeleton points into finger-specific groups.
    
    This utility function takes the 21-point hand skeleton and organizes
    it into a dictionary with separate arrays for each finger. This makes
    it easier to perform finger-specific calculations and analysis.
    
    Args:
        skeleton_pts: Hand skeleton points, shape (21, 3)
            Points are ordered as: wrist, thumb(4), index(4), middle(4), ring(4), pinky(4)
    
    Returns:
        Dictionary with finger names as keys and point arrays as values:
            - "thumb": Wrist + 4 thumb points, shape (5, 3)
            - "index": Wrist + 4 index points, shape (5, 3) 
            - "middle": Wrist + 4 middle points, shape (5, 3)
            - "ring": Wrist + 4 ring points, shape (5, 3)
            - "pinky": Wrist + 4 pinky points, shape (5, 3)
    """
    n_fingers = len(skeleton_pts) - 1  # Exclude wrist point
    npts_per_finger = 4  # MCP, PIP, DIP, TIP for each finger
    
    # Create finger arrays by combining wrist with each finger's points
    list_fingers = [
        np.vstack([skeleton_pts[0], skeleton_pts[i : i + npts_per_finger]])
        for i in range(1, n_fingers, npts_per_finger)
    ]
    
    # Return organized finger dictionary
    return {
        "thumb": list_fingers[0], 
        "index": list_fingers[1], 
        "middle": list_fingers[2], 
        "ring": list_fingers[3], 
        "pinky": list_fingers[4]
    }