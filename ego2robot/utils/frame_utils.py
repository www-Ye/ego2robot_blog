"""Map rendered frames back to their source-video frames."""

from pathlib import Path
import numpy as np


def source_frame_indices(training_data, episode_dir, setup):
    indices = training_data.get("source_frame_indices")
    if indices is None:
        # Older renderer outputs only stored sequential output-frame numbers.
        # Recover the actual mapping from the action stage, never infer it.
        for side in ("left", "right"):
            path = Path(episode_dir) / "action_processor" / f"actions_{side}_{setup}.npz"
            if path.exists():
                with np.load(path) as actions:
                    indices = actions["union_indices"].copy()
                break
    if indices is None:
        raise ValueError("Missing source frame indices; retain the action outputs or rerun robot_inpaint")
    indices = np.asarray(indices)
    if (indices.shape != (len(training_data["valid"]),)
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(np.diff(indices) <= 0)):
        raise ValueError("Source frame indices do not match the rendered sequence")
    return indices
