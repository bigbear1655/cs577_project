"""Build causal velocity features from the three TCP-relative observations."""

import numpy as np
from scipy.spatial.transform import Rotation


def append_proprio_velocities(history, period_s):
    """Keep the 30 pose/angle inputs and append both ten-component velocity intervals."""
    history = np.asarray(history, dtype=float)
    if history.shape[-2:] != (3, 10) or not np.isfinite(period_s) or period_s <= 0:
        raise ValueError("Expected three ten-component observations and a positive sampling period")
    velocity = np.diff(history, axis=-2) / period_s
    before = Rotation.from_rotvec(history[..., :-1, 3:6].reshape(-1, 3))
    after = Rotation.from_rotvec(history[..., 1:, 3:6].reshape(-1, 3))
    # Both rotations are in the current observation's TCP frame.
    omega = (after * before.inv()).as_rotvec().reshape(velocity[..., 3:6].shape)
    velocity[..., 3:6] = omega / period_s
    leading = history.shape[:-2]
    return np.concatenate((history.reshape(*leading, 30), velocity.reshape(*leading, 20)), axis=-1)
