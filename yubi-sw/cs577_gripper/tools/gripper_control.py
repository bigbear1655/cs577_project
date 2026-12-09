#!/usr/bin/env python3
"""Serve the four-axis CS577 gripper controller on localhost. Use --live for Dynamixel hardware."""

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
import signal
import threading
import time


TICKS_PER_DEGREE = 4096 / 360
POSITION_MODE = 3
DEFAULT_RPM = 40.0
MIN_RPM = 1.0
MAX_RPM = 103.0  # Shared control, bounded by the slower model's rated no-load speed.
VELOCITY_UNIT_RPM = 0.229
ACCELERATION_UNIT_RPM_PER_SECOND = 214.577 / 60
RAMP_SECONDS = 0.65
BUS_WATCHDOG = 50  # 1 s in units of 20 ms
LEASE_SECONDS = 2.5
GROUP_FEEDBACK_MAX_AGE_NS = 90_000_000
HOLD_GOAL_TOLERANCE_TICKS = 1
ARMING_POSITION_TOLERANCE_TICKS = 5

REGISTERS = {
    "drive": (10, 1), "mode": (11, 1), "offset": (20, 4),
    "maximum": (48, 4), "minimum": (52, 4), "torque": (64, 1),
    "error": (70, 1), "watchdog": (98, 1), "accel": (108, 4),
    "speed": (112, 4), "goal": (116, 4), "position": (132, 4),
}
FEEDBACK_START = REGISTERS["torque"][0]
FEEDBACK_LENGTH = sum(REGISTERS["position"]) - FEEDBACK_START


@dataclass(frozen=True)
class Axis:
    id: int
    model: int
    name: str
    low: int
    high: int
    low_label: str
    high_label: str
    center: float | None = None
    reference_ticks: int = 0
    reference_degrees: float = 0.0
    reference_homing_offset: int | None = None

    @property
    def minimum(self):
        return self.reference_ticks + math.ceil((self.low - self.reference_degrees) * TICKS_PER_DEGREE)

    @property
    def maximum(self):
        return self.reference_ticks + math.floor((self.high - self.reference_degrees) * TICKS_PER_DEGREE)

    def contains(self, ticks):
        return self.minimum <= ticks <= self.maximum

    def angle(self, ticks):
        return self.reference_degrees + (ticks - self.reference_ticks) / TICKS_PER_DEGREE

    def target(self, degrees):
        if type(degrees) not in (int, float) or not self.low <= degrees <= self.high:
            raise ValueError(f"ID {self.id}: 목표 각도는 {self.low}~{self.high}°여야 합니다.")
        # Keep quantization inside the specified degree interval, including its endpoints.
        target = self.reference_ticks + round((degrees - self.reference_degrees) * TICKS_PER_DEGREE)
        return min(self.maximum, max(self.minimum, target))


AXES = {
    axis.id: axis for axis in (
        Axis(1, 1070, "여닫기", 20, 333, "최대 닫힘", "최대 열림"),
        Axis(2, 1070, "중심 비틀기", 20, 275, "왼쪽 최대 위", "오른쪽 최대 위", 147.5),
        # These encoder readings were captured at the current retracted positions with torque off.
        Axis(3, 1200, "엄지 앞뒤", 20, 190, "최대 인장", "최대 수축",
             reference_ticks=2380, reference_degrees=190, reference_homing_offset=-910),
        Axis(4, 1200, "검지 앞뒤", 20, 190, "최대 수축", "최대 인장",
             reference_ticks=202, reference_degrees=20, reference_homing_offset=0),
    )
}


class DynamixelBus:
    def __init__(self, device):
        from dynamixel_sdk import COMM_SUCCESS, GroupSyncRead, GroupSyncWrite, PacketHandler, PortHandler

        if not Path(device).is_char_device():
            raise RuntimeError(f"시리얼 장치를 찾을 수 없습니다: {device}")
        self.port = PortHandler(device)
        self.packet = PacketHandler(2.0)
        self.success = COMM_SUCCESS
        self.group_reader = GroupSyncRead(self.port, self.packet, FEEDBACK_START, FEEDBACK_LENGTH)
        self.group_writer = GroupSyncWrite(self.port, self.packet, *REGISTERS["goal"])
        try:
            if not self.port.setBaudRate(57600):
                raise RuntimeError(f"{device}에서 57600 baud를 열지 못했습니다.")
            self.port.ser.exclusive = True
            for axis in AXES.values():
                model, result, error = self.packet.ping(self.port, axis.id)
                self.check(axis, "ping", result, error)
                if model != axis.model:
                    raise RuntimeError(f"ID {axis.id}: 예상 모델 {axis.model}, 응답 모델 {model}")
                self.group_reader.addParam(axis.id)
        except BaseException:
            self.close()
            raise

    def check(self, axis, register, result, error):
        if result != self.success or error & 0x7F:
            detail = self.packet.getTxRxResult(result) if result != self.success else self.packet.getRxPacketError(error)
            raise RuntimeError(f"ID {axis.id} {register}: {detail}")

    def read(self, axis, name):
        address, width = REGISTERS[name]
        reader = getattr(self.packet, f"read{width}ByteTxRx")
        value, result, error = reader(self.port, axis.id, address)
        self.check(axis, name, result, error)
        if name in ("offset", "position") and value >= 1 << 31:
            value -= 1 << 32
        return value

    def feedback(self, axis):
        return self.motion_state(axis)[0]

    def motion_state(self, axis):
        # Read these three fields together so the FTDI latency is paid once per motor.
        values, result, error = self.packet.readTxRx(self.port, axis.id, FEEDBACK_START, FEEDBACK_LENGTH)
        self.check(axis, "feedback", result, error)
        return self.decode_feedback(axis, values)

    def decode_feedback(self, axis, values):
        if len(values) != FEEDBACK_LENGTH:
            raise RuntimeError(f"ID {axis.id}: incomplete position feedback")

        def position(name):
            address, width = REGISTERS[name]
            index = address - FEEDBACK_START
            return int.from_bytes(bytes(values[index:index + width]), "little", signed=True)

        feedback = (position("position"), values[0], values[REGISTERS["error"][0] - FEEDBACK_START])
        return feedback, position("goal"), values[REGISTERS["watchdog"][0] - FEEDBACK_START]

    def feedback_group(self):
        result = self.group_reader.txPacket()
        if result != self.success:
            raise RuntimeError(self.packet.getTxRxResult(result))
        # Drain every reply and retain each motor's protocol error instead of
        # discarding it in the SDK's group-read convenience method.
        replies = [self.packet.readRx(self.port, axis.id, FEEDBACK_LENGTH) for axis in AXES.values()]
        feedback = {}
        for axis, (data, result, error) in zip(AXES.values(), replies, strict=True):
            self.check(axis, "sync feedback", result, error)
            feedback[axis.id] = self.decode_feedback(axis, data)
        return feedback

    def write_goals(self, goals):
        self.group_writer.clearParam()
        for motor_id, ticks in goals.items():
            if not self.group_writer.addParam(motor_id, list(ticks.to_bytes(4, "little", signed=True))):
                raise RuntimeError(f"ID {motor_id}: cannot queue the synchronized goal")
        result = self.group_writer.txPacket()
        if result != self.success:
            raise RuntimeError(self.packet.getTxRxResult(result))

    def write(self, axis, name, value, *, verify=True):
        address, width = REGISTERS[name]
        writer = getattr(self.packet, f"write{width}ByteTxRx")
        result, error = writer(self.port, axis.id, address, value)
        self.check(axis, name, result, error)
        if verify:
            observed = self.read(axis, name)
            if observed != value:
                raise RuntimeError(f"ID {axis.id}: {name} 레지스터 값 확인 실패 "
                                   f"(expected={value}, read={observed})")

    def close(self):
        if self.port.is_open:
            self.port.closePort()


class DemoBus:
    """Use the same validation and state machine without opening a serial device."""

    def __init__(self):
        self.values = {}
        for axis in AXES.values():
            position = axis.target(axis.center if axis.center is not None else (axis.low + axis.high) / 2)
            state = dict.fromkeys(REGISTERS, 0)
            state.update(mode=POSITION_MODE, minimum=axis.minimum, maximum=axis.maximum,
                         position=position, goal=position, offset=axis.reference_homing_offset or 0)
            self.values[axis.id] = state

    def read(self, axis, name):
        return self.values[axis.id][name]

    def feedback(self, axis):
        return tuple(self.read(axis, key) for key in ("position", "torque", "error"))

    def motion_state(self, axis):
        return self.feedback(axis), self.read(axis, "goal"), self.read(axis, "watchdog")

    def feedback_group(self):
        return {axis.id: self.motion_state(axis) for axis in AXES.values()}

    def write_goals(self, goals):
        for motor_id, ticks in goals.items():
            self.write(AXES[motor_id], "goal", ticks)

    def write(self, axis, name, value, *, verify=True):
        state = self.values[axis.id]
        state[name] = value
        if name == "goal" and state["torque"]:
            state["position"] = value

    def close(self):
        pass


class Controller:
    def __init__(self, bus, live):
        self.bus = bus
        self.live = live
        self.lock = threading.RLock()
        self.token = secrets.token_urlsafe(32)
        self.owner = None
        self.expires = 0.0
        self.active = {}
        self.goals = {}
        self.rpm = DEFAULT_RPM
        self.profiles = {}
        self.messages = {}
        self.settings = {}
        self.samples = {}
        self.group_feedback = None
        self.group_sample_at = -math.inf
        self.shutdown = threading.Event()
        for axis in AXES.values():
            self.settings[axis.id] = self.read_settings(axis)
        self.worker = threading.Thread(target=self.monitor, daemon=True)
        self.worker.start()

    def read_settings(self, axis):
        return {name: self.bus.read(axis, name) for name in ("mode", "drive", "offset", "minimum", "maximum")}

    def config_issue(self, axis, settings):
        if settings["drive"] != 0:
            return "Drive Mode 0이 필요합니다."
        offset = settings["offset"]
        if axis.reference_homing_offset is not None and offset != axis.reference_homing_offset:
            return "모터의 Homing Offset이 보정할 때와 달라서 수축점 보정이 필요합니다."
        if not (-1024 <= offset <= 1024 and 0 <= axis.minimum - offset <= axis.maximum - offset <= 4095):
            return "현재 Homing Offset에서 지정 범위가 단일 회전을 벗어납니다."
        return None

    def config_matches(self, axis, settings):
        return settings["mode"] == POSITION_MODE and (settings["minimum"], settings["maximum"]) == (axis.minimum, axis.maximum)

    def velocity_setting(self):
        return min(math.floor(MAX_RPM / VELOCITY_UNIT_RPM), round(self.rpm / VELOCITY_UNIT_RPM))

    def apply_profile(self, axis):
        velocity = self.velocity_setting()
        actual_rpm = velocity * VELOCITY_UNIT_RPM
        acceleration = max(1, round(actual_rpm / (ACCELERATION_UNIT_RPM_PER_SECOND * RAMP_SECONDS)))
        profile = (acceleration, velocity)
        if self.profiles.get(axis.id) != profile:
            self.bus.write(axis, "accel", acceleration)
            self.bus.write(axis, "speed", velocity)
            self.profiles[axis.id] = profile

    def configure(self):
        if self.active or any(self.bus.read(axis, "torque") for axis in AXES.values()):
            raise ValueError("모든 모터의 토크를 끈 뒤 하드 리밋을 저장하세요.")
        for axis in AXES.values():
            try:
                settings = self.read_settings(axis)
                issue = self.config_issue(axis, settings)
                if issue:
                    raise ValueError(issue)
                if settings["mode"] != POSITION_MODE:
                    self.bus.write(axis, "mode", POSITION_MODE)
                    settings = self.read_settings(axis)
                first, second = ("minimum", "maximum") if axis.maximum < settings["minimum"] else ("maximum", "minimum")
                requested = {"minimum": axis.minimum, "maximum": axis.maximum}
                for name in (first, second):
                    if settings[name] != requested[name]:
                        self.bus.write(axis, name, requested[name])
                self.messages.pop(axis.id, None)
            except (RuntimeError, ValueError) as exc:
                self.messages[axis.id] = str(exc)
            finally:
                self.settings[axis.id] = self.read_settings(axis)

    def enable(self, axis, owner):
        if self.owner not in (None, owner):
            raise ValueError("다른 브라우저 탭에서 조종 중입니다.")
        if axis.id in self.active:
            return
        position, saved = self.check_start(axis)
        try:
            self.prepare_goal(axis, owner, position, saved)
            self.torque_on(axis, position)
        except RuntimeError:
            self.stop(axis)
            raise

    def check_start(self, axis):
        settings = self.settings[axis.id] = self.read_settings(axis)
        issue = self.config_issue(axis, settings)
        if issue:
            raise ValueError(issue)
        if not self.config_matches(axis, settings):
            raise ValueError("이 축의 모드와 하드 리밋을 먼저 저장하세요.")
        if self.bus.read(axis, "torque") or self.bus.read(axis, "error"):
            raise ValueError("모터가 이미 활성 상태이거나 하드웨어 오류가 있습니다.")
        position = self.bus.read(axis, "position")
        if not axis.contains(position) or not 0 <= position - settings["offset"] <= 4095:
            raise ValueError(f"현재 위치가 {axis.low}~{axis.high}° 범위 안에 있어야 합니다.")
        saved = {name: self.bus.read(axis, name) for name in ("accel", "speed", "watchdog")}
        return position, saved

    def prepare_goal(self, axis, owner, position, saved):
        self.active[axis.id] = saved
        self.owner = owner
        self.expires = time.monotonic() + LEASE_SECONDS
        self.bus.write(axis, "watchdog", 0)
        self.apply_profile(axis)
        # With torque off the motor can refresh Goal Position from its encoder.
        # Validate the actual hold goal against fresh feedback at torque enable.
        self.bus.write(axis, "goal", position, verify=False)

    def check_hold(self, axis, position, expected_torque):
        sample, goal, watchdog = self.bus.motion_state(axis)
        current, torque, error = sample
        if (torque != expected_torque or error or watchdog != BUS_WATCHDOG
                or not axis.contains(current) or not axis.contains(goal)
                or abs(current - goal) > HOLD_GOAL_TOLERANCE_TICKS
                or max(abs(current - position), abs(goal - position)) > ARMING_POSITION_TOLERANCE_TICKS):
            raise RuntimeError(f"ID {axis.id}: 시작 위치 유지 확인 실패 "
                               f"(position={current}, goal={goal}, initial={position}, "
                               f"torque={torque}, hardware_error=0x{error:02x}, watchdog={watchdog})")
        return sample, goal

    def torque_on(self, axis, position):
        self.bus.write(axis, "watchdog", BUS_WATCHDOG)
        self.check_hold(axis, position, expected_torque=0)
        self.bus.write(axis, "torque", 1)
        self.samples[axis.id], self.goals[axis.id] = self.check_hold(axis, position, expected_torque=1)
        self.messages.pop(axis.id, None)

    def enable_group(self, owner):
        if self.owner is not None or self.active:
            raise ValueError("모터 4개를 켜기 전에 모든 축의 토크를 끄세요.")
        starts = {axis.id: self.check_start(axis) for axis in AXES.values()}
        try:
            for axis in AXES.values():
                self.prepare_goal(axis, owner, *starts[axis.id])
            for axis in AXES.values():
                self.torque_on(axis, starts[axis.id][0])
            self.group_feedback = None
            self.verify_group_feedback()
            self.expires = time.monotonic() + LEASE_SECONDS
        except RuntimeError:
            for axis in AXES.values():
                self.stop(axis)
            raise

    def stop(self, axis):
        saved = self.active.get(axis.id)
        if saved is None:
            return
        self.group_sample_at = -math.inf
        self.group_feedback = None
        try:
            self.bus.write(axis, "torque", 0)
        except RuntimeError as exc:
            self.messages[axis.id] = f"토크 끄기 확인 실패: {exc}"
            self.expires = 0
            return
        self.active.pop(axis.id)
        self.goals.pop(axis.id, None)
        self.profiles.pop(axis.id, None)
        if not self.active:
            self.owner = None
        try:
            self.bus.write(axis, "watchdog", 0)
        except RuntimeError as exc:
            self.messages[axis.id] = str(exc)
        for name, value in saved.items():
            try:
                self.bus.write(axis, name, 0 if name == "watchdog" and value == 255 else value)
            except RuntimeError as exc:
                self.messages[axis.id] = str(exc)

    def move(self, axis, degrees, owner):
        target = axis.target(degrees)
        if self.owner != owner or axis.id not in self.active or time.monotonic() >= self.expires:
            raise ValueError("이 탭에서 해당 모터의 토크를 먼저 켜세요.")
        try:
            self.group_sample_at = -math.inf
            position, torque, error = self.bus.feedback(axis)
            if not torque or error or not axis.contains(position):
                raise RuntimeError("현재 위치 또는 모터 상태가 유효하지 않습니다.")
            if self.goals[axis.id] != target:
                self.apply_profile(axis)
                self.bus.write(axis, "goal", target)
                self.goals[axis.id] = target
        except RuntimeError:
            self.stop(axis)
            raise

    def move_group(self, degrees, owner):
        if not isinstance(degrees, dict) or set(degrees) != {str(axis) for axis in AXES}:
            raise ValueError("degrees must contain targets for motor IDs 1–4")
        targets = {axis.id: axis.target(degrees[str(axis.id)]) for axis in AXES.values()}
        if self.owner != owner or self.active.keys() != AXES.keys() or time.monotonic() >= self.expires:
            raise ValueError("이 탭에서 모터 4개의 토크를 먼저 켜세요.")
        try:
            self.verify_group_feedback()
            if targets != self.goals:
                for axis in AXES.values():
                    self.apply_profile(axis)
                self.bus.write_goals(targets)
                self.goals.update(targets)
                # The next command must confirm that these goals reached the motors.
                self.group_feedback = None
        except RuntimeError:
            for axis in AXES.values():
                self.stop(axis)
            raise

    def read_group_feedback(self):
        self.group_feedback = None
        before = time.monotonic_ns()
        feedback = self.bus.feedback_group()
        stamp = (before + time.monotonic_ns()) // 2
        self.samples.update({i: values for i, (values, _, _) in feedback.items()})
        self.group_feedback = stamp, feedback
        return stamp, feedback

    def verify_group_feedback(self):
        cached = self.group_feedback
        if cached is None or time.monotonic_ns() - cached[0] > GROUP_FEEDBACK_MAX_AGE_NS:
            cached = self.read_group_feedback()
        stamp, feedback = cached
        for axis in AXES.values():
            (ticks, torque, error), goal, watchdog = feedback[axis.id]
            if not torque or error or watchdog == 255 or not axis.contains(ticks) or goal != self.goals[axis.id]:
                raise RuntimeError(f"ID {axis.id}: torque={torque}, hardware_error=0x{error:02x}, "
                                   f"watchdog={watchdog}, position={ticks}, "
                                   f"goal={goal}, expected_goal={self.goals[axis.id]}")
        self.group_sample_at = stamp / 1e9

    def monitor(self):
        while not self.shutdown.is_set():
            for axis in AXES.values():
                # Release the bus lock between motors so a position command does
                # not wait for four separate USB replies.
                with self.lock:
                    active = axis.id in self.active
                    now = time.monotonic()
                    if active and now >= self.expires:
                        self.stop(axis)
                    if active and now - self.group_sample_at < .15:
                        continue
                    try:
                        position, torque, error = self.bus.feedback(axis)
                        self.samples[axis.id] = (position, torque, error)
                        if axis.id in self.active and (not torque or error or not axis.contains(position)):
                            self.stop(axis)
                            self.messages[axis.id] = "모터 오류 또는 실제 위치 범위 이탈로 제어를 중단했습니다."
                    except RuntimeError as exc:
                        self.samples.pop(axis.id, None)
                        self.messages[axis.id] = str(exc)
                        self.stop(axis)
                if self.shutdown.wait(.003):
                    return
            self.shutdown.wait(0.18)

    def status(self):
        with self.lock:
            axes = []
            for axis in AXES.values():
                settings = self.settings[axis.id]
                pos, torque, error = self.samples.get(axis.id, (None, None, None))
                issue = self.config_issue(axis, settings)
                if not issue and not self.config_matches(axis, settings):
                    issue = "위치 모드와 요청 범위를 모터에 저장하세요."
                if not issue and pos is not None and not axis.contains(pos):
                    issue = "현재 각도가 범위 밖입니다. 토크 OFF 상태에서 위치를 확인하세요."
                if error:
                    issue = f"하드웨어 오류 코드 {error}"
                goal = self.goals.get(axis.id)
                axes.append({
                    "id": axis.id, "name": axis.name, "min": axis.low, "max": axis.high,
                    "lowLabel": axis.low_label, "highLabel": axis.high_label, "center": axis.center,
                    "position": None if pos is None else axis.angle(pos),
                    "goal": None if goal is None else axis.angle(goal),
                    "encoderTicks": pos, "calibrated": axis.reference_homing_offset is not None,
                    "torque": torque, "active": axis.id in self.active,
                    "ready": pos is not None and torque == 0 and issue is None,
                    "message": self.messages.get(axis.id) or issue,
                })
            return {"live": self.live, "token": self.token, "owner": self.owner, "axes": axes,
                    "rpm": self.rpm, "profileRpm": self.velocity_setting() * VELOCITY_UNIT_RPM,
                    "minRpm": MIN_RPM, "maxRpm": MAX_RPM}

    def act(self, body):
        if not isinstance(body, dict) or not isinstance(body.get("owner"), str) or not body["owner"]:
            raise ValueError("유효한 브라우저 세션이 필요합니다.")
        owner, action = body["owner"], body.get("action")
        with self.lock:
            if action == "configure":
                self.configure()
            elif action == "set_rpm":
                if self.owner not in (None, owner):
                    raise ValueError("다른 브라우저 탭에서 조종 중입니다.")
                rpm = body.get("rpm")
                if type(rpm) not in (int, float) or not MIN_RPM <= rpm <= MAX_RPM:
                    raise ValueError(f"속도는 {MIN_RPM:g}~{MAX_RPM:g} rpm이어야 합니다.")
                self.rpm = float(rpm)
            elif action == "heartbeat":
                if self.owner == owner and time.monotonic() < self.expires:
                    self.expires = time.monotonic() + LEASE_SECONDS
            elif action == "enable_group":
                self.enable_group(owner)
            elif action == "move_group":
                self.move_group(body.get("degrees"), owner)
            elif action == "read_feedback":
                stamp, _ = self.read_group_feedback()
                return {**self.status(), "feedbackMonotonicNs": stamp}
            elif action == "stop_all":
                for axis in AXES.values():
                    self.stop(axis)
            else:
                motor_id = body.get("id")
                if type(motor_id) is not int or motor_id not in AXES:
                    raise ValueError("모터 ID는 1~4입니다.")
                axis = AXES[motor_id]
                if action == "enable":
                    self.enable(axis, owner)
                elif action == "disable":
                    self.stop(axis)
                elif action == "move":
                    self.move(axis, body.get("degrees"), owner)
                else:
                    raise ValueError("지원하지 않는 제어 명령입니다.")
        return self.status()

    def close(self):
        self.shutdown.set()
        self.worker.join()
        with self.lock:
            for axis in AXES.values():
                self.stop(axis)
        self.bus.close()


class Handler(BaseHTTPRequestHandler):
    def allowed_host(self):
        return self.headers.get("Host", "").split(":", 1)[0] in ("localhost", "127.0.0.1")

    def reply(self, code, data, content_type="application/json; charset=utf-8"):
        if isinstance(data, dict):
            data = json.dumps(data, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.allowed_host():
            self.reply(403, {"error": "localhost에서 열어 주세요."})
        elif self.path == "/":
            self.reply(200, Path(__file__).with_suffix(".html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            self.reply(200, self.server.controller.status())
        else:
            self.reply(404, {"error": "페이지를 찾을 수 없습니다."})

    def do_POST(self):
        controller = self.server.controller
        if self.path != "/api/action":
            self.reply(404, {"error": "페이지를 찾을 수 없습니다."})
            return
        if not self.allowed_host() or self.headers.get("X-Gripper-Token") != controller.token:
            self.reply(403, {"error": "브라우저를 새로고침하세요."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < size <= 2048:
                raise ValueError("유효한 JSON 명령이 필요합니다.")
            body = json.loads(self.rfile.read(size))
            state = controller.act(body)
        except (RuntimeError, ValueError) as exc:
            self.reply(400, {"error": str(exc)})
        else:
            self.reply(200, state)

    def log_message(self, *args):
        pass


def interrupt(_signal, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="use real motors instead of demo mode")
    parser.add_argument("--device", default="/dev/ttyUSB0")
    parser.add_argument("--web-port", default=8766, type=int)
    args = parser.parse_args()

    with ThreadingHTTPServer(("127.0.0.1", args.web_port), Handler) as server:
        try:
            bus = DynamixelBus(args.device) if args.live else DemoBus()
        except ImportError as exc:
            parser.error(f"Dynamixel SDK가 필요합니다: {exc}")
        try:
            controller = Controller(bus, args.live)
        except BaseException:
            bus.close()
            raise
        server.controller = controller
        signal.signal(signal.SIGTERM, interrupt)
        print(f"Gripper {'LIVE' if args.live else 'DEMO'}: http://localhost:{args.web_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            controller.close()


if __name__ == "__main__":
    main()
