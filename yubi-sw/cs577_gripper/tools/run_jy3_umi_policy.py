#!/usr/bin/env python3
"""Synchronize live JY_3 observations and run the native UMI policy."""

import argparse
from collections import deque
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from contextlib import contextmanager, ExitStack
import json
import math
import os
from pathlib import Path
import sys
from threading import Event, Lock, Thread
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.calibration_teleop import send_left_pose
from cs577_gripper.franka_tcp import DESK_FROM_POLICY_AXES, left_tcp_poses, policy_tcp_to_desk, read_state
from cs577_gripper.gopro_low_latency import MODES, low_latency_camera
from cs577_gripper.gripper_observation import DEFAULT_CONTROLLER, absolute_gripper_sampler
from cs577_gripper.qr_latency import measure_camera, rgb_frame
from cs577_gripper.workspace_wall import WorkspaceWall
from tools.calibrate_robot_gopro import camera_stream
from tools.replay_small_screw_arm import MAX_DEG_S, MAX_MM_S
from tools.replay_small_screw_finger import AXES, MAX_RPM, MIN_RPM, GripperReplay

PERIOD_NS = 100_000_000
DEFAULT_CHECKPOINT = ROOT / "reviews/jy/jy3_umi_official/checkpoints/latest.ckpt"
DEFAULT_UMI = ROOT.parents[1] / "universal_manipulation_interface"
DEFAULT_DATASET = Path("/dev/shm/cs577-jy3-umi-native.zarr.zip")
OBS_KEYS = {"camera0_rgb", "robot0_eef_pos", "robot0_eef_rot_axis_angle",
            "robot0_eef_rot_axis_angle_wrt_start", "robot0_gripper_width"}


@contextmanager
def stream_history(sample, length, *, period_s):
    rows = deque(maxlen=length)
    stopped, lock = Event(), Lock()
    error = None

    def pump():
        nonlocal error
        while not stopped.is_set():
            started = time.monotonic()
            try:
                row = sample()
                if row is not None:
                    with lock:
                        if rows and row[0] < rows[-1][0]:
                            rows.clear()
                        if not rows or row[0] != rows[-1][0]:
                            rows.append(row)
                        error = None
            except (OSError, ValueError, RuntimeError, KeyError, cv2.error) as exc:
                with lock:
                    error = str(exc)
                stopped.wait(.05)
            stopped.wait(max(0.0, period_s - (time.monotonic() - started)))

    def snapshot():
        with lock:
            return list(rows), error

    worker = Thread(target=pump, daemon=True)
    worker.start()
    try:
        yield snapshot
    finally:
        stopped.set()
        worker.join()


def timed_read(clock_ns, read):
    before = clock_ns()
    value = np.asarray(read(), dtype=np.float64)
    after = clock_ns()
    if after < before or not np.isfinite(value).all():
        return None
    return (before + after) // 2, value, (after - before) / 1e6


def at_time(rows, stamp_ns, *, tcp=False, max_gap_ns=PERIOD_NS):
    times = [row[0] for row in rows]
    right = int(np.searchsorted(times, stamp_ns))
    if right < len(times) and times[right] == stamp_ns:
        return rows[right][1]
    if right == 0 or right == len(times) or times[right] - times[right - 1] > max_gap_ns:
        return None
    a, b = rows[right - 1][1], rows[right][1]
    fraction = (stamp_ns - times[right - 1]) / (times[right] - times[right - 1])
    value = a + fraction * (b - a)
    if tcp:
        value[3:] = Slerp([0., 1.], Rotation.from_quat([a[3:], b[3:]]))(fraction).as_quat()
    return value


def observation(frames, tcp_rows, motor_rows, delay_ns, now_ns, *, motor_gap_ns=PERIOD_NS):
    if len(frames) < 2:
        return None
    current = frames[-1]
    if not 0 <= now_ns - current[0] <= 2 * PERIOD_NS:
        return None
    previous = min(frames[:-1], key=lambda frame: abs(current[0] - PERIOD_NS - frame[0]))
    if abs(current[0] - previous[0] - PERIOD_NS) > .45 * PERIOD_NS:
        return None
    timestamps = np.array([previous[0] - delay_ns, current[0] - delay_ns], dtype=np.int64)
    tcp = [at_time(tcp_rows, stamp, tcp=True) for stamp in timestamps]
    motor = [at_time(motor_rows, stamp, max_gap_ns=motor_gap_ns) for stamp in timestamps]
    if any(row is None for row in [*tcp, *motor]):
        return None
    tcp = np.array(tcp)
    env = {"camera0_rgb": np.stack([previous[1], current[1]]).astype(np.float32) / 255,
           "robot0_eef_pos": tcp[:, :3], "robot0_eef_rot_axis_angle": Rotation.from_quat(tcp[:, 3:]).as_rotvec(),
           "robot0_gripper_width": np.stack(motor)}
    return timestamps, env


def model_observation(env, config, start):
    from umi.real_world.real_inference_util import get_real_umi_obs_dict

    return get_real_umi_obs_dict(env, config.shape_meta, config.task.pose_repr.obs_pose_repr,
                                 episode_start_pose=[start])


def load_model(checkpoint, device):
    import dill
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import torch

    payload = torch.load(checkpoint, map_location="cpu", pickle_module=dill, weights_only=False)
    config = payload["cfg"]
    if (set(config.shape_meta.obs) != OBS_KEYS or tuple(config.shape_meta.action.shape) != (13,)
            or config.shape_meta.action.horizon != 16 or config.task.obs_down_sample_steps != 1
            or config.task.pose_repr.obs_pose_repr != "relative"
            or config.task.pose_repr.action_pose_repr != "relative"
            or config.policy.obs_encoder.model_name != "vit_base_patch16_clip_224.openai"):
        raise ValueError("Expected the native JY_3 UMI checkpoint with relative TCP and four motors")
    policy_config = OmegaConf.create(OmegaConf.to_container(config.policy, resolve=True))
    policy_config.obs_encoder.pretrained = False  # The trained vision weights are already in the checkpoint.
    model = instantiate(policy_config)
    model.load_state_dict(payload["state_dicts"]["ema_model"], strict=True)
    return model.eval().to(device), config


def predict(model, config, env, start):
    import torch

    inputs = model_observation(env, config, start)
    batch = {key: torch.as_tensor(value[None], device=model.device, dtype=torch.float32)
             for key, value in inputs.items()}
    with torch.inference_mode(), torch.autocast(model.device.type, dtype=torch.bfloat16,
                                               enabled=model.device.type == "cuda"):
        result = model.predict_action(batch)["action"][0].float().cpu().numpy()
    if result.shape != (16, 13) or not np.isfinite(result).all():
        raise RuntimeError("Invalid native UMI action tensor")
    return result


def targets(action, env, exposure_ns, now_ns, arm_lead_ns, gripper_lead_ns):
    from umi.common.pose_util import pose10d_to_mat, pose_to_mat

    if np.any(np.linalg.norm(np.cross(action[:, 3:6], action[:, 6:9]), axis=-1) < 1e-6):
        raise RuntimeError("The policy predicted a degenerate rotation")
    anchor = pose_to_mat(np.r_[env["robot0_eef_pos"][-1], env["robot0_eef_rot_axis_angle"][-1]])
    goal = anchor @ pose10d_to_mat(action[:, :9])
    angles = np.rad2deg(action[:, 9:])
    result = []
    for index, (matrix, motors) in enumerate(zip(goal, angles, strict=True)):
        scheduled = int(exposure_ns) + index * PERIOD_NS
        tcp = [*matrix[:3, 3].tolist(), *Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist()]
        arm_dispatch = scheduled - arm_lead_ns
        motor_dispatch = scheduled - gripper_lead_ns
        result.append({"index": index, "target_time_ns": scheduled,
                       "usable": min(arm_dispatch, motor_dispatch) >= now_ns,
                       "arm_dispatch_ns": arm_dispatch, "motor_dispatch_ns": motor_dispatch,
                       "base_policy_tcp": tcp, "left_desk_tcp": policy_tcp_to_desk(tcp),
                       "motor_target_deg": motors.tolist()})
    return result


def scheduled_goal(goals, ready_ns, last_command_ns, command_period_ns):
    if command_period_ns == PERIOD_NS:
        return next((goal for goal in goals
                     if min(goal["arm_dispatch_ns"], goal["motor_dispatch_ns"]) >= ready_ns
                     and goal["target_time_ns"] - last_command_ns >= .8 * PERIOD_NS), None)

    origin = goals[0]["target_time_ns"]
    arm_lead_ns = origin - goals[0]["arm_dispatch_ns"]
    motor_lead_ns = origin - goals[0]["motor_dispatch_ns"]
    stamp = max(origin, ready_ns + max(arm_lead_ns, motor_lead_ns), last_command_ns + command_period_ns)
    index, remainder = divmod(stamp - origin, PERIOD_NS)
    if stamp > goals[-1]["target_time_ns"]:
        return None
    a = goals[index]
    if remainder == 0:
        return a
    b = goals[index + 1]
    fraction = remainder / PERIOD_NS
    tcp_a, tcp_b = np.asarray(a["base_policy_tcp"]), np.asarray(b["base_policy_tcp"])
    xyz = tcp_a[:3] + fraction * (tcp_b[:3] - tcp_a[:3])
    quat = Slerp([0, 1], Rotation.from_quat([tcp_a[3:], tcp_b[3:]]))(fraction).as_quat()
    motors = (1 - fraction) * np.asarray(a["motor_target_deg"]) + fraction * np.asarray(b["motor_target_deg"])
    tcp = [*xyz.tolist(), *quat.tolist()]
    return {"index": index + fraction, "target_time_ns": stamp, "usable": True,
            "arm_dispatch_ns": stamp - arm_lead_ns, "motor_dispatch_ns": stamp - motor_lead_ns,
            "base_policy_tcp": tcp, "left_desk_tcp": policy_tcp_to_desk(tcp),
            "motor_target_deg": motors.tolist()}


def demo_workspace(path, start, floor_m, *, lock_roll_pitch=False):
    import zarr
    from umi.common.pose_util import pose_to_mat

    with zarr.ZipStore(str(path), mode="r") as store:
        archive = zarr.group(store=store)
        end_indexes = archive["meta/episode_ends"][:]
        native = np.c_[archive["data/robot0_eef_pos"][:], archive["data/robot0_eef_rot_axis_angle"][:]]
    live_base_from_tcp = pose_to_mat(start)
    absolute = pose_to_mat(native)
    rows = [live_base_from_tcp @ np.linalg.inv(absolute[a]) @ absolute[a:b]
            for a, b in zip(np.r_[0, end_indexes[:-1]], end_indexes, strict=True)]
    workspace = np.concatenate(rows)
    desk_rotation = Rotation.from_matrix(workspace[:, :3, :3]) * DESK_FROM_POLICY_AXES.inv()
    start_desk = policy_tcp_to_desk(np.r_[start[:3], Rotation.from_rotvec(start[3:]).as_quat()].tolist())
    return WorkspaceWall(start_desk, np.c_[workspace[:, :3, 3], desk_rotation.as_quat()], floor_m,
                         lock_roll_pitch=lock_roll_pitch)


def fresh_value(snapshot, clock_ns, label):
    rows, error = snapshot()
    age_ns = clock_ns() - rows[-1][0] if rows else None
    if error or age_ns is None or not 0 <= age_ns <= 2 * PERIOD_NS:
        detail = error or ("no samples" if age_ns is None else f"stale sample ({age_ns / 1e6:.1f} ms)")
        raise RuntimeError(f"Missing recent {label} feedback: {detail}")
    return rows[-1][1]


def dispatch(clock_ns, stamp, operation, cancelled):
    delay_s = (stamp - clock_ns()) / 1e9
    if cancelled.wait(max(0., delay_s)):
        return
    if clock_ns() - stamp > PERIOD_NS // 2:
        raise RuntimeError("Missed the action dispatch time")
    sent_ns = clock_ns()
    operation()
    return {"sent_ns": sent_ns, "request_rtt_ms": (clock_ns() - sent_ns) / 1e6}


def execute_target(args, goal, wall, previous, send_arm, hand, pool, tcp, motor, clock_ns):
    current = policy_tcp_to_desk(fresh_value(tcp, clock_ns, "TCP").tolist())
    wall.check_observed(current, position_slack_m=.012, rotation_slack_rad=math.radians(6))
    distance_mm = np.linalg.norm(np.asarray(current[:3]) - previous[:3]) * 1000
    rotation_error = Rotation.from_quat(current[3:]).inv() * Rotation.from_quat(previous[3:])
    angle_deg = math.degrees(rotation_error.magnitude())
    if distance_mm > 12 or angle_deg > args.tcp_tracking_rotation_deg:
        raise RuntimeError(
            f"TCP tracking error from previous target: {distance_mm:.2f} mm, {angle_deg:.2f} deg "
            f"(limits 12 mm, {args.tcp_tracking_rotation_deg:g} deg)"
        )
    step_s = 1 / args.command_hz
    bounded, clipped = wall.goal(
        goal["left_desk_tcp"], previous,
        max_step_m=MAX_MM_S * args.arm_speed_scale * step_s / 1000,
        max_step_rad=math.radians(MAX_DEG_S * args.arm_speed_scale * step_s),
    )
    current_motor = np.rad2deg(fresh_value(motor, clock_ns, "gripper"))
    max_motor_step = args.rpm * 6 * step_s
    delta = np.clip(np.asarray(goal["motor_target_deg"]) - current_motor, -max_motor_step, max_motor_step)
    ticks = [axis.target(float(np.clip(value, axis.low, axis.high)))
             for axis, value in zip(AXES.values(), current_motor + delta, strict=True)]
    cancelled = Event()
    arm = pool.submit(dispatch, clock_ns, goal["arm_dispatch_ns"], lambda: send_arm(bounded), cancelled)
    fingers = pool.submit(dispatch, clock_ns, goal["motor_dispatch_ns"], lambda: hand.move(ticks), cancelled)
    futures = (arm, fingers)
    try:
        completed, _ = wait(futures, return_when=FIRST_EXCEPTION)
        for future in completed:
            future.result()
    finally:
        cancelled.set()
        wait(futures)
    return {"index": goal["index"], "left_desk_tcp": bounded, "workspace_clipped": clipped,
            "motor_goal_ticks": ticks, "arm": arm.result(), "gripper": fingers.result()}


def read_period_ms(rows):
    elapsed = np.diff([row[0] for row in rows[-20:]])
    return float(np.median(elapsed) / 1e6) if len(elapsed) else None


def preview(args, model, config, next_frame, clock_ns):
    from umi.common.cv_util import get_image_transform

    def camera_sample():
        item = next_frame(.1)
        if item is None:
            return None
        frame = rgb_frame(item[1])
        if frame is None:
            return None
        transform = get_image_transform(frame.shape[1::-1], (224, 224))
        return item[0], transform(frame)

    def tcp_sample():
        return timed_read(clock_ns, lambda: left_tcp_poses(read_state(args.robot, timeout=.5))["policy_tcp_pose"])

    sample_gripper = absolute_gripper_sampler(args.controller)

    def motor_sample():
        before = time.monotonic_ns()
        stamp, angles = sample_gripper()
        clock_after = clock_ns()
        after = time.monotonic_ns()
        if not before <= stamp <= after:
            raise ValueError("The gripper controller must be on the same host as the policy")
        return stamp + (clock_after - after), angles, (after - before) / 1e6

    delay, arm_lead, gripper_lead = [round(ms * 1e6) for ms in
                                   (args.camera_latency_ms, args.arm_latency_ms, args.gripper_latency_ms)]
    command_period_ns = round(1e9 / args.command_hz)
    with ExitStack() as stack:
        camera = stack.enter_context(stream_history(camera_sample, 32, period_s=0))
        tcp = stack.enter_context(stream_history(tcp_sample, 160, period_s=.02))
        motor = stack.enter_context(stream_history(motor_sample, 160, period_s=.05))
        log = stack.enter_context(args.output.open("x", encoding="utf-8")) if args.output else None
        hand = wall = None
        arm_sent = False
        previous = None
        last_command_time = 0
        if args.execute:
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))

            def send_arm(desk):
                nonlocal arm_sent
                arm_sent = True
                send_left_pose(args.robot, desk)

            def hold_arm():
                if arm_sent:
                    try:
                        send_left_pose(args.robot, policy_tcp_to_desk(fresh_value(tcp, clock_ns, "TCP").tolist()))
                    except (OSError, ValueError, RuntimeError) as exc:
                        print(f"Could not send a final left-arm hold: {exc}", file=sys.stderr)

        start = None
        previous_exposure = 0
        watchdog = time.monotonic() + 8
        for _ in range(args.samples):
            while True:
                frames, camera_error = camera()
                tcp_rows, tcp_error = tcp()
                motor_rows, motor_error = motor()
                synced = observation(frames, tcp_rows, motor_rows, delay, clock_ns(),
                                     motor_gap_ns=command_period_ns)
                if synced is not None and synced[0][-1] >= previous_exposure + command_period_ns * .8:
                    break
                if time.monotonic() >= watchdog:
                    raise RuntimeError(f"No synchronized observation. Camera {camera_error or len(frames)}, "
                                       f"TCP {tcp_error or len(tcp_rows)}, motor {motor_error or len(motor_rows)}")
                time.sleep(.005)
            stamps, env = synced
            previous_exposure = stamps[-1]
            if start is None:
                start = np.r_[env["robot0_eef_pos"][-1], env["robot0_eef_rot_axis_angle"][-1]]
                if args.execute:
                    wall = demo_workspace(args.dataset, start, args.min_base_z, lock_roll_pitch=args.lock_roll_pitch)
                    previous = wall.start
                    wall.check_floor(policy_tcp_to_desk(fresh_value(tcp, clock_ns, "TCP").tolist()))
                    hand = GripperReplay(args.controller, tuple(AXES.values()))
                    stack.callback(hand.finish)
                    hand.enable(args.rpm)
                    stack.callback(hold_arm)
                    print(json.dumps({"workspace": wall.bounds(), "arm_speed_scale": args.arm_speed_scale,
                                      "gripper_rpm": args.rpm, "command_hz": args.command_hz,
                                      "lock_roll_pitch": args.lock_roll_pitch,
                                      "tcp_tracking_rotation_deg": args.tcp_tracking_rotation_deg},
                                     allow_nan=False), flush=True)
            before = time.monotonic_ns()
            output = predict(model, config, env, start)
            inference_ms = (time.monotonic_ns() - before) / 1e6
            now = clock_ns()
            goals = targets(output, env, stamps[-1], now, arm_lead, gripper_lead)
            record = {"exposure_ns": stamps.tolist(), "observation_age_ms": (now - stamps[-1]) / 1e6,
                      "image_spacing_ms": (stamps[-1] - stamps[0]) / 1e6, "inference_ms": inference_ms,
                      "tcp_last_read_rtt_ms": tcp_rows[-1][2], "gripper_last_read_rtt_ms": motor_rows[-1][2],
                      "tcp_read_period_ms": read_period_ms(tcp_rows), "gripper_read_period_ms": read_period_ms(motor_rows),
                      "observed_motor_deg": np.rad2deg(env["robot0_gripper_width"]).tolist(),
                      "start_policy_tcp_xyz_rotvec": start.tolist(), "model_action": output.tolist(),
                      "command_hz": args.command_hz, "targets": goals}
            if hand is not None:
                hand.renew()
            ready_ns = clock_ns() + (10_000_000 if hand is not None else 0)
            first = scheduled_goal(goals, ready_ns, last_command_time, command_period_ns)
            if first is not None:
                record["selected_target"] = first
                if hand is not None:
                    try:
                        record["command"] = execute_target(args, first, wall, previous, send_arm, hand,
                                                           pool, tcp, motor, clock_ns)
                    except (OSError, ValueError, RuntimeError) as exc:
                        if log is not None:
                            print(json.dumps({**record, "execution_error": str(exc)}, allow_nan=False),
                                  file=log, flush=True)
                        raise
                    previous = record["command"]["left_desk_tcp"]
                last_command_time = first["target_time_ns"]
            if log is not None:
                print(json.dumps(record, allow_nan=False), file=log, flush=True)
            print(f"촬영 후 {record['observation_age_ms']:.0f} ms · 추론 {inference_ms:.1f} ms · "
                  + (f"실행 목표 인덱스 {first['index']:.2f} · 모터 {np.round(first['motor_target_deg'], 1).tolist()}°"
                     if first else "실행 시각이 남은 목표 없음"), flush=True)
            watchdog = time.monotonic() + 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default=os.environ.get("robot"))
    parser.add_argument("--controller", default=DEFAULT_CONTROLLER)
    parser.add_argument("--gopro", default="172.27.161.51")
    parser.add_argument("--camera-mode", choices=MODES, default="480p")
    parser.add_argument("--existing-camera", action="store_true", help="Use the already-running ROS JPEG topic")
    parser.add_argument("--gopro-early-frames", action="store_true",
                        help="Release complete GoPro HERO9 frames early in direct 480p USB mode")
    parser.add_argument("--measure-camera", action="store_true", help="Read the workstation CS577 QR clock")
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--camera-latency-ms", type=float)
    parser.add_argument("--arm-latency-ms", type=float, default=0)
    parser.add_argument("--gripper-latency-ms", type=float, default=0)
    parser.add_argument("--execute", action="store_true", help="Send one scheduled step per inference")
    parser.add_argument("--command-hz", type=int, choices=(5, 10), default=10,
                        help="Command rate limit; the UMI observation and prediction grid stays at 10 Hz")
    parser.add_argument("--min-base-z", type=float, default=.070,
                        help="Minimum physical Desk TCP z in metres (default: %(default)s)")
    parser.add_argument("--arm-speed-scale", type=float, default=1.0,
                        help="Scale the per-step arm translation and rotation limits (0 < scale <= 1)")
    parser.add_argument("--lock-roll-pitch", action="store_true",
                        help="Keep the Desk TCP pointing down and allow policy yaw within the demo bounds")
    parser.add_argument("--tcp-tracking-rotation-deg", type=float, default=6,
                        help="Maximum rotation error from the previous TCP target before stopping")
    parser.add_argument("--rpm", type=float, default=40, help="Dynamixel position profile speed")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Native Zarr for workspace limits")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--output", type=Path, help="Write raw and scheduled goals to a new JSONL file")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--umi-source", type=Path, default=DEFAULT_UMI)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.gopro_early_frames and (args.existing_camera or args.camera_mode != "480p"):
        parser.error("--gopro-early-frames requires direct GoPro capture in --camera-mode 480p")
    timings = (args.arm_latency_ms, args.gripper_latency_ms)
    if not args.measure_camera:
        if not args.robot or args.camera_latency_ms is None:
            parser.error("--robot and the measured --camera-latency-ms are required")
        timings += (args.camera_latency_ms,)
    if not all(math.isfinite(value) and 0 <= value < 1500 for value in timings) or args.samples < 1:
        parser.error("Use finite delays under 1500 ms and a positive sample count")
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive")
    if not 0 < args.arm_speed_scale <= 1:
        parser.error("--arm-speed-scale must be greater than 0 and at most 1")
    if not 0 < args.tcp_tracking_rotation_deg < 180:
        parser.error("--tcp-tracking-rotation-deg must be between 0 and 180 degrees")
    if args.execute and (args.measure_camera
                         or not math.isfinite(args.min_base_z) or not MIN_RPM <= args.rpm <= MAX_RPM):
        parser.error("--execute requires a finite --min-base-z and an allowed --rpm")
    cv2.setNumThreads(1)
    sys.path.insert(0, str(args.umi_source.resolve()))
    try:
        camera = (camera_stream(args.gopro, True) if args.existing_camera else
                  low_latency_camera(args.gopro, args.camera_mode, early_frames=args.gopro_early_frames))
        if args.measure_camera:
            with camera as (next_frame, clock_ns):
                result = measure_camera(next_frame, clock_ns, args.seconds)
                result["camera_source"] = "ros_jpeg" if args.existing_camera else "low_latency_usb_rgb"
                print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            model, config = load_model(args.checkpoint, args.device)
            with camera as (next_frame, clock_ns):
                preview(args, model, config, next_frame, clock_ns)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
