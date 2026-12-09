"""SpaceMouse teleoperation of the left Panda during stationary calibration capture."""

from contextlib import contextmanager
import json
import sys
from threading import Event, Lock, Thread
import time
from urllib.request import Request, urlopen

import numpy as np
from scipy.spatial.transform import Rotation

from .franka_tcp import left_tcp_poses, read_state
from .transforms import IDENTITY


PERIOD_S = 0.05
LINEAR_M_PER_S = 0.25
ANGULAR_RAD_PER_S = np.deg2rad(180)
DEADZONE = 0.08
INPUT_TIMEOUT_S = 0.18


def left_eef_step(desk_pose, sample, *, yaw_only=False, translation_only=False, linear_m_per_s=LINEAR_M_PER_S,
                  angular_rad_per_s=ANGULAR_RAD_PER_S):
    """Use the DRB left-arm axis signs and a small base-frame increment."""
    linear = np.array([sample.y, -sample.x, sample.z], dtype=float)
    if translation_only:
        angular = np.zeros(3)
    else:
        angular = -np.array([0, 0, sample.yaw] if yaw_only else [sample.roll, sample.pitch, sample.yaw], dtype=float)
    for vector in (linear, angular):
        if not np.isfinite(vector).all():
            raise ValueError("잘못된 SpaceMouse 입력입니다.")
        vector[np.abs(vector) < DEADZONE] = 0
        vector /= max(1.0, np.linalg.norm(vector))
    if not linear.any() and not angular.any():
        return None
    xyz = np.asarray(desk_pose[:3]) + linear * (linear_m_per_s * PERIOD_S)
    quaternion = desk_pose[3:]
    if angular.any():
        rotation = Rotation.from_rotvec(angular * (angular_rad_per_s * PERIOD_S)) * Rotation.from_quat(quaternion)
        quaternion = rotation.as_quat().tolist()
    return [*xyz.tolist(), *quaternion]


def send_left_pose(robot_url, desk_pose):
    body = json.dumps({"left": {"eef_pose": desk_pose}}, allow_nan=False).encode()
    request = Request(f"{robot_url.rstrip('/')}/move_dual_eef", data=body,
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=1) as response:
        result = json.load(response)
    left = result.get("left_pose_command", {})
    # The DRB pose publisher acknowledges its command with the published pose.
    if result.get("status") != "success" or not ("eef_pose" in left or left.get("published")):
        raise RuntimeError(f"왼팔 명령이 수락되지 않았습니다: {result}")
    right = result.get("right_pose_command", {})
    grippers = (result.get(f"{side}_gripper_command", {}) for side in ("left", "right"))
    if "eef_pose" in right or right.get("published") or any(cmd.get("published") for cmd in grippers):
        raise RuntimeError("왼팔 이외의 명령을 보고한 서버에서 텔레옵을 중단합니다.")


class LeftTeleop:
    def __init__(self, robot_url, drb_root, *, step=left_eef_step, bound_goal=None, requires_button=True,
                 command_period_s=PERIOD_S, hold_on_release=False):
        sys.path.insert(0, str(drb_root))
        from robot_infra.devices.spacemouse import pyspacemouse

        candidates = pyspacemouse.list_device_descriptors()
        if not candidates:
            raise RuntimeError("DRB 드라이버에서 SpaceMouse를 찾지 못했습니다.")
        self.driver = pyspacemouse
        first = candidates[0]
        self.device = self.driver.open(device=first["name"], path=first["path"])
        if self.device is None:
            raise RuntimeError("SpaceMouse를 열 수 없습니다.")
        self.robot_url = robot_url
        self.step = step
        self.bound_goal = bound_goal
        self.requires_button = requires_button
        self.command_period_s = command_period_s
        self.hold_on_release = hold_on_release
        self.previous_translation_goal = None
        self.error = None
        self.shutdown = Event()
        self.pause = Event()
        self.motion_lock = Lock()
        self.await_release = requires_button
        self.worker = Thread(target=self.run, daemon=True)
        self.worker.start()

    @contextmanager
    def paused(self):
        self.pause.set()
        try:
            with self.motion_lock:
                self.await_release = True
                self.hold_translation()
                yield
        finally:
            self.pause.clear()

    def latest(self):
        sample = self.device.read()
        # Drain buffered HID reports so a release outranks old motion packets.
        for _ in range(16):
            following = self.device.read()
            if following is None or sample is None or following.t == sample.t:
                return following
            sample = following
        return sample

    def active(self, sample):
        if sample is None or self.pause.is_set():
            return False
        if self.requires_button:
            if not sample.buttons or sample.t < 0:
                return False
            if not sample.buttons[0]:
                self.await_release = False
                return False
        elif self.await_release:
            if not any(sample.buttons or ()) and self.step(IDENTITY, sample) is None:
                self.await_release = False
            return False
        return (not self.await_release and sample.t >= 0
                and self.driver.high_acc_clock() - sample.t <= INPUT_TIMEOUT_S)

    def check(self):
        if self.error is not None:
            raise RuntimeError(f"SpaceMouse 텔레옵 중단: {self.error}") from self.error

    def hold_translation(self):
        previous = self.previous_translation_goal
        if previous is None:
            return
        self.previous_translation_goal = None
        actual = left_tcp_poses(read_state(self.robot_url, timeout=1))["desk_tcp_pose"]
        send_left_pose(self.robot_url, [*actual[:3], *previous[3:]])

    def run(self):
        last_command = 0.0
        try:
            while not self.shutdown.wait(0.005):
                sample = self.latest()
                if self.pause.is_set() or time.monotonic() - last_command < self.command_period_s:
                    continue
                with self.motion_lock:
                    if not self.active(sample) or self.step(IDENTITY, sample) is None:
                        self.hold_translation()
                        continue
                    actual = left_tcp_poses(read_state(self.robot_url, timeout=1))["desk_tcp_pose"]
                    sample = self.latest()
                    if self.shutdown.is_set():
                        break
                    if not self.active(sample):
                        self.hold_translation()
                        continue
                    goal = self.step(actual, sample)
                    if goal is not None:
                        if self.bound_goal is not None:
                            goal = self.bound_goal(actual, goal)
                        if goal is None:
                            self.hold_translation()
                            continue
                        issued_at = time.monotonic()
                        send_left_pose(self.robot_url, goal)
                        if self.hold_on_release:
                            self.previous_translation_goal = None if np.array_equal(goal[:3], actual[:3]) else goal
                            if not last_command:
                                delta_mm = (np.asarray(goal[:3]) - actual[:3]) * 1000
                                print(f"왼팔 첫 명령 수락 · XYZ 증분 {np.round(delta_mm, 2).tolist()} mm", flush=True)
                        last_command = issued_at if self.hold_on_release else time.monotonic()
                    else:
                        self.hold_translation()
        except Exception as exc:
            self.error = exc
            self.shutdown.set()
            print(f"\nSpaceMouse 텔레옵 중단: {exc}", file=sys.stderr, flush=True)

    def close(self):
        self.shutdown.set()
        self.worker.join()
        try:
            if self.error is None:
                self.hold_translation()
        finally:
            self.driver.close()
