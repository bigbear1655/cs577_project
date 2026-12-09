"""Cartesian walls defined by demonstrated Desk TCP pose components."""

import math
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .transforms import pose


class WorkspaceWall:
    def __init__(self, start, demo, floor_m, *, extra_down_m=0.0, lock_roll_pitch=False):
        pose(start)
        rows = np.asarray(demo, dtype=float).copy()
        if rows.ndim != 2 or rows.shape[1] != 7 or len(rows) < 2 or not np.isfinite(rows).all():
            raise ValueError("Expected at least two finite demo TCP poses")
        self.reference = np.asarray(start[3:])
        self.reference = self.reference / np.linalg.norm(self.reference)
        rows[:, 3:] *= np.where(rows[:, 3:] @ self.reference < 0, -1, 1)[:, None]
        self.demo_low, self.high = rows.min(axis=0), rows.max(axis=0)
        self.low = self.demo_low.copy()
        if not math.isfinite(extra_down_m) or extra_down_m < 0:
            raise ValueError("Extra downward TCP travel must be finite and nonnegative")
        self.low[2] -= extra_down_m
        if floor_m is not None:
            if not math.isfinite(floor_m):
                raise ValueError("The TCP floor must be finite")
            self.low[2] = max(self.low[2], floor_m)
        self.floor_m = float(self.low[2])
        if start[2] < self.floor_m:
            raise ValueError("The mean demo start must be at or above the effective hard TCP floor")
        self.yaw_limits = None
        if lock_roll_pitch:
            self.yaw_reference = self._downward_yaw(self.reference)
            yaw = self._relative_yaw(rows[:, 3:])
            self.yaw_limits = float(yaw.min()), float(yaw.max())
            self.start = [*start[:3], *self.reference.tolist()]
        else:
            self.start = list(start[:3]) + self._bounded_quaternion(self.reference, rows[0, 3:], -1.).tolist()

    def bounds(self):
        limits = {
            "pose_order": ["x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"],
            "demo_pose_min": self.demo_low.tolist(),
            "demo_pose_max": self.high.tolist(),
            "pose_min": self.low.tolist(),
            "pose_max": self.high.tolist(),
            "quaternion_sign_reference": self.reference.tolist(),
            "min_base_z_m": self.floor_m,
        }
        if self.yaw_limits is not None:
            limits["downward_yaw_reference_deg"] = math.degrees(self.yaw_reference)
            limits["downward_relative_yaw_limits_deg"] = np.rad2deg(self.yaw_limits).tolist()
        return limits

    def _coordinates(self, value):
        xyz, rotation = pose(value)
        q = rotation.as_quat()
        return np.asarray(xyz), -q if q @ self.reference < 0 else q

    def _inside_quaternion(self, q, tolerance=1e-9):
        return np.all(q >= self.low[3:] - tolerance) and np.all(q <= self.high[3:] + tolerance)

    @staticmethod
    def _downward_yaw(q):
        # A rotation about base Z applied to the downward Desk pose
        # [1, 0, 0, 0] has quaternion [cos(yaw/2), sin(yaw/2), 0, 0].
        return 2 * np.arctan2(q[..., 1], q[..., 0])

    def _relative_yaw(self, q):
        delta = self._downward_yaw(q) - self.yaw_reference
        return np.arctan2(np.sin(delta), np.cos(delta))

    def _downward_quaternion(self, relative_yaw):
        half_yaw = (relative_yaw + self.yaw_reference) / 2
        q = np.array([math.cos(half_yaw), math.sin(half_yaw), 0., 0.])
        return -q if q @ self.reference < 0 else q

    def _bounded_downward_rotation(self, wanted, previous, max_step_rad):
        yaw = float(self._relative_yaw(wanted))
        previous_yaw = float(self._relative_yaw(previous))
        target_yaw = float(np.clip(yaw, *self.yaw_limits))
        previous_rotation = Rotation.from_quat(previous)
        downward = Rotation.from_quat(self._downward_quaternion(previous_yaw))
        tilt = (previous_rotation.inv() * downward).as_rotvec()
        tilt_angle = np.linalg.norm(tilt)
        if tilt_angle > max_step_rad:
            return (previous_rotation * Rotation.from_rotvec(tilt * (max_step_rad / tilt_angle))).as_quat(), yaw != target_yaw
        yaw_step = max_step_rad - tilt_angle
        next_yaw = previous_yaw + float(np.clip(target_yaw - previous_yaw, -yaw_step, yaw_step))
        return self._downward_quaternion(next_yaw), yaw != target_yaw

    def _bounded_quaternion(self, wanted, previous, min_dot):
        if self._inside_quaternion(wanted) and previous @ wanted >= min_dot - 1e-10:
            return wanted
        # Solve inside the quaternion box, on the unit sphere, and within the
        # permitted angular step. Clipping and then normalizing can leave the box.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Values in x were outside bounds during a minimize step",
                                    category=RuntimeWarning)
            result = minimize(
                lambda q: -(q @ wanted), previous, jac=lambda _: -wanted,
                bounds=list(zip(self.low[3:], self.high[3:], strict=True)),
                constraints=(
                    {"type": "eq", "fun": lambda q: q @ q - 1, "jac": lambda q: 2 * q},
                    {"type": "ineq", "fun": lambda q: q @ previous - min_dot, "jac": lambda _: previous},
                ),
                method="SLSQP", options={"ftol": 1e-12, "maxiter": 50},
            )
        if np.isfinite(result.x).all() and abs(np.linalg.norm(result.x) - 1) < 1e-8:
            q = result.x / np.linalg.norm(result.x)
            if self._inside_quaternion(q) and previous @ q >= min_dot - 1e-10:
                return q
        return previous

    def goal(self, requested, previous, *, max_step_m, max_step_rad):
        requested_xyz, requested_quat = self._coordinates(requested)
        prev_xyz, prev_quat = self._coordinates(previous)
        xyz = np.clip(requested_xyz, self.low[:3], self.high[:3])
        position_clipped = bool(np.any(np.abs(requested_xyz - xyz) > 1e-9))
        delta = xyz - prev_xyz
        distance = np.linalg.norm(delta)
        if distance > max_step_m:
            xyz = prev_xyz + delta * (max_step_m / distance)
        if self.yaw_limits is None:
            q = self._bounded_quaternion(requested_quat, prev_quat, math.cos(max_step_rad / 2))
            rotation_clipped = not self._inside_quaternion(requested_quat)
        else:
            q, rotation_clipped = self._bounded_downward_rotation(requested_quat, prev_quat, max_step_rad)
        return [*xyz.tolist(), *q.tolist()], position_clipped or rotation_clipped

    def check_floor(self, current):
        if current[2] < self.floor_m:
            raise RuntimeError(f"Measured TCP z={current[2]:.5f} m is below the hard floor {self.floor_m:.5f} m")

    def check_observed(self, current, *, position_slack_m, rotation_slack_rad):
        self.check_floor(current)
        xyz, quat = self._coordinates(current)
        if self.yaw_limits is None:
            rotation_inside = self._inside_quaternion(quat, tolerance=2 * math.sin(rotation_slack_rad / 4))
        else:
            yaw = self._relative_yaw(quat)
            rotation_inside = self.yaw_limits[0] - rotation_slack_rad <= yaw <= self.yaw_limits[1] + rotation_slack_rad
        if (np.any(xyz < self.low[:3] - position_slack_m) or np.any(xyz > self.high[:3] + position_slack_m)
                or not rotation_inside):
            raise RuntimeError("Measured TCP left the workspace beyond the tracking tolerance")
