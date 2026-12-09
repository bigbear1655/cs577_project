"""Replay Small Screw gripper angles over the existing hard-limited controller."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.gripper_observation import ABSOLUTE_REFERENCE, MOTOR_IDS  # noqa: E402
from tools.gripper_control import AXES, MAX_RPM, MIN_RPM  # noqa: E402


DEFAULT_DATASET = ROOT / "reviews/jy/small_screw_diffusion/dataset_encoder_absolute"


def load_trajectory(folder, selector, axes, *, close_offset_deg=0.0):
    metadata = json.loads((folder / "dataset.json").read_text())
    observation = metadata["gripper_observation"]
    if (observation["reference"], observation["motor_ids"], observation["joint_units"]) != (
            ABSOLUTE_REFERENCE, list(MOTOR_IDS), "radians"):
        raise ValueError("Replay requires absolute radian motor positions in Dynamixel ID order")
    with np.load(folder / "episodes.npz", allow_pickle=False) as episodes:
        keys = sorted(key for key in episodes.files if key.endswith("/state"))
        episode_names = sorted({key.split("/", 1)[0] for key in keys})
        if selector.isdecimal():
            index = int(selector) - 1
            if not 0 <= index < len(episode_names):
                raise ValueError("Episode number is outside the dataset")
            selector = episode_names[index]
        matches = [key for key in keys if key.split("/", 1)[0] == selector]
        if len(matches) != 1:
            raise ValueError("Select an episode with a single contiguous trajectory")
        columns = [7 + MOTOR_IDS.index(axis.id) for axis in axes]
        values = np.rad2deg(episodes[matches[0]][:, columns].astype(float))
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Invalid fingertip trajectory")
    targets = []
    for axis, channel in zip(axes, values.T, strict=True):
        if channel.min() < axis.low - .0001 or channel.max() > axis.high + .0001:
            raise ValueError(f"ID {axis.id}: replay leaves the hard limits")
        if axis.id == 1:
            channel = channel - close_offset_deg
        # Bound the closing offset and absorb floating-point error at the endpoints.
        targets.append([axis.target(float(q)) for q in channel.clip(axis.low, axis.high)])
    return selector, np.array(targets).T, metadata["fps"]


def log_value(values):
    return values[0].item() if len(values) == 1 else values.tolist()


class GripperReplay:
    def __init__(self, address, axes):
        self.url = address.rstrip("/") + "/api"
        self.axes = axes
        self.motor_ids = tuple(axis.id for axis in axes)
        self.owner = f"cs577-replay-{uuid4().hex}"
        initial = self.request("state")
        self.token, self.original_rpm = initial["token"], initial["rpm"]
        self.initial = self.checked(initial, False)
        self.heartbeat_at = 0.0

    def request(self, route, body=None, timeout=1.5):
        headers = {} if body is None else {"Content-Type": "application/json", "X-Gripper-Token": self.token}
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        try:
            with urlopen(Request(f"{self.url}/{route}", data=data, headers=headers), timeout=timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            error = json.load(exc).get("error", str(exc))
            raise RuntimeError(error) from exc

    def action(self, action, *, timeout=1.5, **kwargs):
        return self.request("action", {"action": action, "owner": self.owner, **kwargs}, timeout)

    def checked(self, state, active):
        if state["live"] is not True or state["owner"] != (self.owner if active else None):
            raise RuntimeError("Controller is in demo mode or the gripper belongs to another session")
        rows = {row["id"]: row for row in state["axes"]}
        if len(state["axes"]) != len(AXES) or set(rows) != set(AXES):
            raise RuntimeError("The controller did not report the expected motor IDs")
        for motor_id, axis in AXES.items():
            row = rows[motor_id]
            torque = int(active and motor_id in self.motor_ids)
            if (type(row["encoderTicks"]) is not int or not axis.contains(row["encoderTicks"])
                    or row["active"] != bool(torque) or row["torque"] != torque):
                raise RuntimeError(f"ID {motor_id}: expected torque={torque}, got torque={row['torque']}, "
                                   f"active={row['active']}, ticks={row['encoderTicks']}. "
                                   f"{row['message'] or 'No additional motor status'}")
        if not active and any(not rows[i]["ready"] for i in self.motor_ids):
            raise RuntimeError("Gripper hard limit or hardware readiness check failed")
        return np.array([rows[i]["encoderTicks"] for i in self.motor_ids])

    def renew(self):
        if time.monotonic() >= self.heartbeat_at:
            self.checked(self.action("heartbeat"), True)
            self.heartbeat_at = time.monotonic() + .45

    def move(self, ticks):
        degrees = {}
        for axis, target in zip(self.axes, ticks, strict=True):
            if not axis.contains(target):
                raise ValueError(f"ID {axis.id}: command is outside the hard limits")
            degrees[str(axis.id)] = float(axis.angle(target))
        if len(self.axes) == 1:
            motor_id = self.motor_ids[0]
            state = self.action("move", id=motor_id, degrees=degrees[str(motor_id)])
        else:
            state = self.action("move_group", degrees=degrees)
        return self.checked(state, True)

    def settle(self, ticks, verify_scene):
        current = self.move(ticks)
        deadline = time.monotonic() + 2.5 + np.max(np.abs(ticks-current))*360/(4096*25)
        since = None
        while time.monotonic() < deadline:
            self.renew()
            verify_scene()
            # For a group, each successive read also acknowledges the preceding
            # synchronized goal before the next command can be issued.
            observed = self.move(ticks) if len(self.axes) > 1 else self.checked(self.request("state"), True)
            now = time.monotonic()
            if np.max(np.abs(observed - ticks)) <= 24:
                since = now if since is None else since
                if now - since >= .3:
                    return observed
            else:
                since = None
            time.sleep(.08)
        raise RuntimeError("Gripper failed to settle at the requested starting or return position")

    def enable(self, rpm):
        state = self.action("set_rpm", rpm=rpm)
        if abs(state["profileRpm"] - rpm) > .25:
            raise RuntimeError("The controller did not accept the requested RPM")
        if len(self.motor_ids) == 1:
            self.action("enable", id=self.motor_ids[0])
            time.sleep(.4)
            state = self.request("state")
        else:
            state = self.action("enable_group", timeout=5)
        counts = self.checked(state, True)
        if np.max(np.abs(counts - self.initial)) > 6:
            raise RuntimeError("Unexpected position change while enabling torque")

    def finish(self):
        state = self.request("state")
        if state["owner"] == self.owner:
            state = self.action("stop_all", timeout=5)
        if state["owner"] is None:
            self.action("set_rpm", rpm=self.original_rpm)
            state = self.action("read_feedback")
        return self.checked(state, False)


def replay(args, axes, episode, ticks, source_fps, fixed_targets, *, tracking_tolerance_deg=None):
    if args.gopro:
        import cv2
        from tools.calibrate_robot_gopro import camera_stream

        cv2.setNumThreads(1)
        camera = camera_stream(args.gopro, False)

        def background(jpeg):
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise RuntimeError("The GoPro frame could not be decoded")
            return cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA)[:150]
    else:
        camera = nullcontext((None, None))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    motor_ids = [axis.id for axis in axes]
    if fixed_targets:
        label = "retracted_fingers"
    else:
        label = f"id{motor_ids[0]}" if len(axes) == 1 else "all_axes"
    output = args.output or DEFAULT_DATASET.parent / "replays" / f"{label}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    limits = [[axis.low, axis.high] for axis in axes]
    log = {"episode": episode, "motor_ids": motor_ids, "source_fps": source_fps, "command_hz": args.hz,
           "profile_rpm": args.rpm, "hard_limits_deg": limits[0] if len(axes) == 1 else limits, "commands": []}
    if len(axes) == 1:
        log["motor_id"] = motor_ids[0]
    if fixed_targets:
        log["fixed_target_ticks"] = fixed_targets
    if args.close_offset_deg:
        log["close_offset_deg"] = args.close_offset_deg
    if tracking_tolerance_deg is not None:
        log["tracking_tolerance_deg"] = tracking_tolerance_deg

    def angles(counts):
        return log_value(np.array([axis.angle(value) for axis, value in zip(axes, counts, strict=True)]))
    with camera as (frame, _):
        image = None
        last_frame = 0.0
        if frame is not None:
            reference_jpeg = args.scene_reference.read_bytes()
            reference = background(reference_jpeg)

        def verify_scene():
            nonlocal image, last_frame
            if frame is None:
                return
            item = frame(0.0)
            now = time.monotonic()
            if item is None:
                if now - last_frame > 1.25:
                    raise RuntimeError("GoPro scene feedback stopped")
                return
            _, image = item
            if float(cv2.absdiff(background(image), reference).mean()) > 10:
                raise RuntimeError("Scene changed during the replay")
            last_frame = now

        control = GripperReplay(args.controller, axes)
        log["initial_ticks"] = log_value(control.initial)
        return_ticks = np.array([fixed_targets.get(axis.id, tick)
                                 for axis, tick in zip(axes, control.initial, strict=True)])
        phase = "scene check"
        try:
            if frame is not None:
                last_frame = time.monotonic()
                while image is None:
                    verify_scene()
                    time.sleep(.025)
                (output / "before.jpg").write_bytes(image)
            phase = "enabling torque"
            control.enable(args.rpm)
            if fixed_targets:
                phase = "retracting the fingers"
                log["retracted_before_replay_ticks"] = log_value(control.settle(return_ticks, verify_scene))
            phase = "moving to the first frame"
            log["position_at_replay_start_ticks"] = log_value(control.settle(ticks[0], verify_scene))
            print(f"Replaying {len(ticks)} samples at {args.hz:g} Hz on motor IDs {motor_ids}", flush=True)
            start = time.monotonic()
            previous = start - 1/args.hz
            phase = "replay"
            for index, target in enumerate(ticks):
                control.renew()
                verify_scene()
                due = max(start + index/args.hz, previous + 1/args.hz)
                time.sleep(max(0, due - time.monotonic()))
                previous = time.monotonic()
                observed = control.move(target)
                entry = {"frame": index, "elapsed_s": previous-start, "target_ticks": log_value(target),
                         "observed_ticks": log_value(observed), "target_deg": angles(target),
                         "observed_deg": angles(observed)}
                log["commands"].append(entry)
                if tracking_tolerance_deg is not None:
                    tolerance_ticks = tracking_tolerance_deg * 4096 / 360
                    deadline = time.monotonic() + 1.25
                    # The first feedback read can precede the new position command.
                    while True:
                        control.renew()
                        verify_scene()
                        measured = control.move(target)
                        entry["tracked_deg"] = angles(measured)
                        entry["tracked_at_s"] = time.monotonic() - start
                        if np.max(np.abs(measured - target)) <= tolerance_ticks:
                            break
                        if time.monotonic() >= deadline:
                            raise RuntimeError(f"Tracking timeout at frame {index}: target {angles(target)}, "
                                               f"measured {angles(measured)}")
                        time.sleep(.035)
            log["replay_completed"] = True
            if image is not None:
                (output / "end_of_replay.jpg").write_bytes(image)
            phase = "returning to the initial position"
            log["returned_before_release_ticks"] = log_value(control.settle(return_ticks, verify_scene))
        except (Exception, KeyboardInterrupt) as exc:
            log["failure"] = {"phase": phase, "message": str(exc) or type(exc).__name__}
            raise
        finally:
            try:
                log["released_ticks"] = log_value(control.finish())
            except (Exception, KeyboardInterrupt) as exc:
                log["cleanup_error"] = str(exc) or type(exc).__name__
                if "failure" not in log:
                    raise
            finally:
                (output / "replay.json").write_text(json.dumps(log, indent=2) + "\n")
                print(f"Saved feedback to {output / 'replay.json'}", flush=True)


def interrupted(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--episode", default="2", help="capture-order number or episode ID")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--axis", type=int, choices=(3, 4), default=4)
    selection.add_argument("--all", action="store_true", help="replay all four gripper motors together")
    selection.add_argument("--retracted-fingers", action="store_true",
                           help="replay IDs 1 and 2 with IDs 3 and 4 held at full retraction")
    parser.add_argument("--hz", type=float, default=10, help="send each recorded sample once at this command rate")
    parser.add_argument("--rpm", type=float, default=20)
    parser.add_argument("--close-offset-deg", type=float, default=0.0,
                        help="close ID 1 by this additional angle during replay, within its hard limits")
    parser.add_argument("--controller", default="http://127.0.0.1:8766")
    parser.add_argument("--gopro", help="GoPro IP for scene monitoring during execution")
    parser.add_argument("--scene-reference", type=Path, help="recent image of the visually checked work area")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if (not 0 < args.hz <= 30 or not MIN_RPM <= args.rpm <= MAX_RPM
            or (args.gopro and not args.scene_reference)):
        parser.error("Use a positive rate up to 30 Hz, a valid gripper RPM, and a scene reference with GoPro monitoring")
    axes = tuple(AXES.values()) if args.all or args.retracted_fingers else (AXES[args.axis],)
    if not np.isfinite(args.close_offset_deg) or args.close_offset_deg < 0:
        parser.error("--close-offset-deg must be finite and nonnegative")
    if args.close_offset_deg and AXES[1] not in axes:
        parser.error("--close-offset-deg requires --all or --retracted-fingers")
    fixed_targets = {}
    if args.retracted_fingers:
        # The thumb's angle increases as it retracts, while the index angle decreases.
        fixed_targets = {3: AXES[3].maximum, 4: AXES[4].minimum}
    try:
        replayed_axes = tuple(axis for axis in axes if axis.id not in fixed_targets)
        episode, ticks, source_fps = load_trajectory(args.dataset, args.episode, replayed_axes,
                                                    close_offset_deg=args.close_offset_deg)
        if fixed_targets:
            channels = dict(zip((axis.id for axis in replayed_axes), ticks.T, strict=True))
            channels.update({i: np.full(len(ticks), target) for i, target in fixed_targets.items()})
            ticks = np.column_stack([channels[axis.id] for axis in axes])
        print(f"{episode} · {len(ticks)} samples, {(len(ticks)-1)/args.hz:.1f} s at {args.hz:g} Hz "
              f"(source {source_fps} Hz)", flush=True)
        for axis, channel in zip(axes, ticks.T, strict=True):
            if axis.id in fixed_targets:
                angle = f"{axis.angle(fixed_targets[axis.id]):.2f}° 고정 (최대 수축)"
            else:
                angle = f"{axis.angle(channel.min()):.2f}–{axis.angle(channel.max()):.2f}°"
            print(f"ID {axis.id} {axis.name} · {angle}", flush=True)
        if args.execute:
            signal.signal(signal.SIGTERM, interrupted)
            replay(args, axes, episode, ticks, source_fps, fixed_targets)
    except (KeyError, OSError, ValueError, RuntimeError, KeyboardInterrupt) as exc:
        parser.exit(1, f"{parser.prog}: {exc or 'interrupted'}\n")


if __name__ == "__main__":
    main()
