"""Recalibrate magnetic encoder channels at each transition's start timestamp."""

import numpy as np

from roboworld100.data.calibration import calibrate_gripper


def recalibrate_action_grippers(
    actions,
    timestamps_ns,
    left_times,
    left_values,
    right_times,
    right_values,
    *,
    left_closed,
    left_open,
    right_closed,
    right_open,
):
    actions = np.asarray(actions, np.float32)
    times = np.asarray(timestamps_ns, np.int64)
    if actions.shape != (len(times) - 1, 20) or np.any(np.diff(times) <= 0):
        raise ValueError("Expected 20D actions on the transition timeline")
    result = actions.copy()
    for index, t, v, closed, opened in [
        (9, left_times, left_values, left_closed, left_open),
        (19, right_times, right_values, right_closed, right_open),
    ]:
        t = np.asarray(t, np.int64)
        if t.ndim != 1 or not len(t) or len(t) != len(v) or np.any(np.diff(t) < 0):
            raise ValueError("Invalid magnetic encoder timestamps")
        right = np.minimum(np.searchsorted(t, times[:-1]), len(t) - 1)
        left = np.maximum(right - 1, 0)
        nearest = np.where(
            np.abs(t[left] - times[:-1]) <= np.abs(t[right] - times[:-1]), left, right
        )
        result[:, index] = calibrate_gripper(v, closed, opened)[nearest]
    return result
