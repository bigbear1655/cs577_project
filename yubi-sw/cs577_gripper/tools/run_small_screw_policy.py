"""Run the trained Small Screw policy with bounded Cartesian and finger targets."""

import argparse
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
import importlib.util
import json
import math
from pathlib import Path
import select
import signal
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.apriltag_pose import make_detector  # noqa: E402
from cs577_gripper.calibration_teleop import LeftTeleop, left_eef_step, send_left_pose  # noqa: E402
from cs577_gripper.franka_tcp import desk_to_policy_tcp, policy_tcp_to_desk  # noqa: E402
from cs577_gripper.hand_eye import pose_list  # noqa: E402
from cs577_gripper.proprioception import append_proprio_velocities  # noqa: E402
from cs577_gripper.relative import rotation_to_vector  # noqa: E402
from cs577_gripper.small_screw_reference import demo_reference  # noqa: E402
from cs577_gripper.transforms import compose, inverse, pose, tcp_from_camera  # noqa: E402
from cs577_gripper.workspace_wall import WorkspaceWall  # noqa: E402
from tools.calibrate_robot_gopro import camera_stream, detect_frame  # noqa: E402
from tools.replay_small_screw_arm import (  # noqa: E402
    MAX_DEG_S, MAX_MM_S, TRACKING_WAIT_S,
    WORKSPACE_FEEDBACK_DEG, WORKSPACE_FEEDBACK_MM, pose_error, robot_pose,
)
from tools.replay_small_screw_finger import AXES, DEFAULT_DATASET, MAX_RPM, MIN_RPM, GripperReplay, interrupted  # noqa: E402


PERIOD_S = .1
DEFAULT_POLICY = DEFAULT_DATASET.parent / "policy_encoder_absolute/policy.pt"
DEFAULT_CALIBRATION = ROOT / "reviews/jy/robot_camera_calibration/20261206T122328Z/calibration.json"
DEFAULT_BOARD_ALIGNMENT = DEFAULT_CALIBRATION.parent.parent / "20261206T144604Z/small_screw_start_views.json"
HANDHELD_URDF = ROOT / "hardware/handheld_gripper_description/urdf/handheld_gripper.urdf"
RESET_CLEARANCE_M = .015
RESET_TRANSIT_LIMIT = (12.0, 6.0)  # mm, degrees of error from the last command
RESET_ARRIVAL_LIMIT = (8.0, 5.0)
POLICY_TRACKING_LIMIT = (10.0, 5.0)
SPACEMOUSE_LINEAR_MM_S = 35.0
SPACEMOUSE_YAW_DEG_S = 20.0
STATIONARY_TCP = [0., 0., 0., 0., 0., 0., 1.]


@dataclass
class Observation:
    stamp: float
    tcp: list
    motors_rad: np.ndarray
    tag: tuple | None
    tag_age_s: float
    detected: bool


def observation_vector(history, max_tag_age):
    """Match the checkpoint layout in the latest TCP frame."""
    anchor = inverse(pose(history[-1].tcp))
    rows = []
    for item in history:
        xyz, rotation = compose(anchor, pose(item.tcp))
        proprio = np.r_[xyz, rotation.as_rotvec(), item.motors_rad]
        if max_tag_age is not None:
            tag_features = np.zeros(9)
            if item.tag is not None and item.tag_age_s <= max_tag_age:
                xyz, rotation = compose(anchor, item.tag)
                tag_features = np.r_[xyz, rotation_to_vector(rotation, "rot6d")]
            proprio = np.r_[tag_features, item.detected, min(item.tag_age_s, max_tag_age), proprio]
        rows.append(proprio)
    return np.concatenate(rows).astype(np.float32)


def observation_history(recent):
    latest = recent[-1]
    stamps = [item.stamp for item in recent]
    timeline = [(item.stamp, item.tcp) for item in recent]
    history = []
    for target in (latest.stamp - 2 * PERIOD_S, latest.stamp - PERIOD_S):
        upper = int(np.searchsorted(stamps, target))
        if upper < len(stamps) and abs(stamps[upper] - target) < 1e-6:
            history.append(recent[upper])
            continue
        interpolated = tcp_at(timeline, target)
        if interpolated is None:
            return None
        a, b = recent[upper - 1], recent[upper]
        dt = target - a.stamp
        motors = a.motors_rad + (b.motors_rad - a.motors_rad) * (dt / (b.stamp - a.stamp))
        history.append(Observation(target, pose_list(interpolated), motors, a.tag, a.tag_age_s + dt,
                                   a.detected and dt <= PERIOD_S / 2))
    return [*history, latest]


def tcp_at(timeline, stamp):
    stamps = np.array([t for t, _ in timeline])
    index = int(np.searchsorted(stamps, stamp))
    if index < len(stamps) and stamps[index] == stamp:
        return pose(timeline[index][1])
    if index == 0 or index == len(stamps) or stamps[index] - stamps[index - 1] > .25:
        return None
    a, b = [pose(timeline[i][1]) for i in (index - 1, index)]
    times = stamps[index - 1:index + 1] - stamps[index - 1]
    dt = stamp - stamps[index - 1]
    xyz = np.asarray(a[0]) + (np.asarray(b[0]) - a[0]) * (dt / times[1])
    r = Slerp(times, Rotation.from_quat([a[1].as_quat(), b[1].as_quat()]))(dt)
    return xyz, r


def motor_goals(policy_degrees, *, close_offset_deg=0.0):
    desired_degrees = np.array(policy_degrees, dtype=float)
    desired_degrees[0] -= close_offset_deg  # ID 1 closes toward smaller angles.
    axes = tuple(AXES.values())
    degrees = np.clip(desired_degrees, [a.low for a in axes], [a.high for a in axes])
    clipped = [axis.id for axis, raw, bounded in zip(axes, desired_degrees, degrees, strict=True) if raw != bounded]
    return np.array([a.target(float(value)) for a, value in zip(axes, degrees, strict=True)]), clipped


def policy_targets(anchor, action, wall, previous, demo_tcp_from_tcp=None, *, close_offset_deg=0.0):
    if np.shape(action) != (10,) or not np.isfinite(action).all():
        raise RuntimeError("Policy predicted an invalid action")
    current = pose(anchor.tcp)
    requested = compose(current, (action[:3], Rotation.from_rotvec(action[3:6])))
    if demo_tcp_from_tcp is not None:
        current = compose(current, demo_tcp_from_tcp)
        requested = compose(requested, demo_tcp_from_tcp)
    raw_delta = (np.asarray(requested[0]) - current[0]) * 1000
    requested = policy_tcp_to_desk(pose_list(requested))
    target, clipped = wall.goal(requested, previous, max_step_m=MAX_MM_S * PERIOD_S / 1000,
                                max_step_rad=math.radians(MAX_DEG_S * PERIOD_S))
    ticks, clipped_motors = motor_goals(np.degrees(anchor.motors_rad + action[6:]), close_offset_deg=close_offset_deg)
    return target, ticks, {"workspace_clipped": clipped, "motor_limits_clipped": clipped_motors,
                           "raw_tcp_delta_base_mm": raw_delta.tolist()}


def load_policy(checkpoint, diffusion_policy_source, device, *, action_steps=1):
    import torch

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    layout = saved["layout"]
    config = saved["model_config"]
    gripper = layout.get("gripper_observation", {})
    tag_ids = layout["tag_ids"]
    architecture = saved.get("architecture", "diffusion")
    uses_velocity = "velocity_features" in layout
    expected_input_size = 63 if tag_ids else 50 if uses_velocity else 30
    action_indices = layout["action_indices_at_30hz"]
    horizon = len(action_indices)
    if (tag_ids not in ([], [4]) or gripper.get("reference") != "dynamixel_absolute"
            or gripper.get("motor_ids") != list(AXES)
            or layout["observation_indices_at_30hz"] != [-6, -3, 0]
            or action_indices != list(range(3, 3 * (horizon + 1), 3))
            or config["global_cond_dim"] != expected_input_size
            or config["input_dim"] != 10):
        raise ValueError("Expected the absolute-encoder Small Screw checkpoint with 10 Hz actions")
    if not 1 <= action_steps <= horizon:
        raise ValueError(f"--action-steps must be between 1 and this policy's horizon ({horizon})")
    if uses_velocity and (tag_ids or layout.get("velocity_intervals_at_30hz") != [[-6, -3], [-3, 0]]):
        raise ValueError("Expected a proprio-only policy with two 100 ms velocity intervals")
    if architecture == "mlp":
        from tools.train_small_screw_policy import build_mlp

        if config["horizon"] != horizon:
            raise ValueError("MLP action horizon disagrees with the checkpoint layout")
        model = build_mlp(**config).to(device)
        predict = model
    elif architecture == "diffusion":
        source = diffusion_policy_source.resolve()
        if not (source / "diffusion_policy/model/diffusion/conditional_unet1d.py").is_file():
            raise FileNotFoundError(f"Diffusion Policy checkout not found at {source}")
        sys.path.insert(0, str(source))
        from diffusers import DDIMScheduler
        from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
        from tools.train_small_screw_diffusion import sample_actions

        model = ConditionalUnet1D(**config).to(device)
        scheduler = DDIMScheduler(**saved["scheduler_config"])

        def predict(observations):
            return sample_actions(model, scheduler, observations, samples_per_observation=layout["num_action_samples"],
                                  horizon=horizon)
    elif architecture in ("act", "bc", "bc_gmm"):
        from tools.small_screw_policy_backends import build_chunk_model

        if config["horizon"] != horizon or not uses_velocity or tag_ids:
            raise ValueError("Expected a proprioceptive Small Screw benchmark checkpoint")
        model, predict, _ = build_chunk_model(architecture, config, diffusion_policy_source.resolve().parent, device)
    elif architecture == "knn":
        from sklearn.neighbors import KNeighborsRegressor

        if config["horizon"] != horizon or not uses_velocity or tag_ids:
            raise ValueError("Expected a proprioceptive Small Screw retrieval checkpoint")
        memory = saved["state_dict"]
        regressor = KNeighborsRegressor(n_neighbors=config["n_neighbors"], weights="distance").fit(
            memory["features"].numpy(), memory["actions"].numpy().reshape(-1, horizon * config["input_dim"]))
        model = None

        def predict(observations):
            commands = regressor.predict(observations.cpu().numpy()).reshape(-1, horizon, config["input_dim"])
            return torch.from_numpy(commands)
    else:
        raise ValueError(f"Unsupported policy architecture: {architecture}")
    if model is not None:
        model.load_state_dict(saved["state_dict"])
        model.eval()
    normalizer = saved["normalizer"]
    mean = normalizer["obs_mean"].numpy()
    scale = normalizer["obs_scale"].numpy()
    center = normalizer["action_center"].numpy()
    span = normalizer["action_scale"].numpy()

    @torch.inference_mode()
    def action(features):
        batched = features.ndim == 2
        features = np.atleast_2d(features)
        if uses_velocity:
            features = append_proprio_velocities(features.reshape(-1, 3, 10), PERIOD_S).astype(np.float32)
        normalized = np.clip((features - mean) / scale, -12, 12)
        observations = torch.as_tensor(normalized, device=device)
        predictions = predict(observations).cpu().numpy()
        commands = predictions * span + center
        selected = commands[:, 0] if action_steps == 1 else commands[:, :action_steps]
        return selected if batched else selected[0]

    return action, layout["tag_max_age_s"] if tag_ids else None


def check_observed(wall, current):
    wall.check_observed(current, position_slack_m=WORKSPACE_FEEDBACK_MM / 1000,
                        rotation_slack_rad=math.radians(WORKSPACE_FEEDBACK_DEG))


def terminal_key(timeout):
    if not select.select([sys.stdin], [], [], timeout)[0]:
        return None
    line = sys.stdin.readline()
    if not line or line.strip().lower() == "q":
        return "quit"
    return "enter" if not line.strip() else None


def wait_reset_pose(robot, wall, hand, goal, stage, *, limits=RESET_ARRIVAL_LIMIT):
    max_mm, max_degrees = limits
    deadline = time.monotonic() + TRACKING_WAIT_S
    while True:
        hand.renew()
        current = robot_pose(robot)
        wall.check_floor(current)
        mm, degrees = pose_error(goal, current)
        if mm <= max_mm and degrees <= max_degrees:
            return current
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Reset {stage}: TCP error {mm:.2f} mm, {degrees:.2f}° "
                               f"(allowed {max_mm:g} mm, {max_degrees:g}°)")
        time.sleep(.04)


def move_reset_segment(robot, wall, hand, initial, target, stage):
    mm, degrees = pose_error(initial, target)
    count = max(math.ceil(mm / (MAX_MM_S * PERIOD_S)), math.ceil(degrees / (MAX_DEG_S * PERIOD_S)))
    if count == 0:
        return wait_reset_pose(robot, wall, hand, target, stage)
    rotations = Slerp([0, 1], Rotation.from_quat([initial[3:], target[3:]]))
    xyz = np.array([initial[:3], target[:3]])
    previous = initial
    last_sent = time.monotonic()
    for ratio in np.arange(1, count+1) / count:
        time.sleep(max(0., last_sent + PERIOD_S - time.monotonic()))
        wait_reset_pose(robot, wall, hand, previous, stage, limits=RESET_TRANSIT_LIMIT)
        point = [*((1-ratio)*xyz[0] + ratio*xyz[1]).tolist(), *rotations(ratio).as_quat().tolist()]
        wall.check_floor(point)
        last_sent = time.monotonic()
        send_left_pose(robot, point)
        previous = point
    return wait_reset_pose(robot, wall, hand, target, stage)


def reset_to_mean(robot, wall, hand, start_ticks, current):
    wall.check_floor(current)
    start = wall.start
    # Lift before crossing the work area and set the hand while elevated.
    transit_z = max(current[2], min(start[2] + RESET_CLEARANCE_M, wall.high[2]))
    lifted = [current[0], current[1], transit_z, *current[3:]]
    transit = [start[0], start[1], transit_z, *start[3:]]
    move_reset_segment(robot, wall, hand, current, lifted, "lift")
    move_reset_segment(robot, wall, hand, lifted, transit, "transit")
    hand.settle(start_ticks, lambda: wait_reset_pose(robot, wall, hand, transit, "gripper settle"))
    reached = move_reset_segment(robot, wall, hand, transit, start, "mean start")
    check_observed(wall, reached)
    return reached


def wait_to_start(robot, wall, hand):
    print("Enter로 정책 시작 · q + Enter로 종료", flush=True)
    while True:
        hand.renew()
        current = robot_pose(robot)
        check_observed(wall, current)
        key = terminal_key(.1)
        if key == "quit":
            return None
        if key == "enter":
            measured = wait_reset_pose(robot, wall, hand, wall.start, "mean start")
            wall.check_observed(measured, position_slack_m=0., rotation_slack_rad=0.)
            return measured


def bound_manual_goal(wall, current, goal):
    wall.check_floor(current)
    # If already outside an XYZ side wall, allow small increments back toward it.
    low = np.minimum(current[:3], wall.low[:3])
    high = np.maximum(current[:3], wall.high[:3])
    goal[:3] = np.clip(goal[:3], low, high).tolist()
    return None if goal == current else goal


def wait_manual_start(teleop, hand):
    print("SpaceMouse 왼쪽 버튼을 누른 채 XYZ·yaw 조작 · Enter로 손가락 정책 시작 · q + Enter로 종료",
          flush=True)
    while True:
        teleop.check()
        if hand is not None:
            hand.renew()
        key = terminal_key(.1)
        if key is not None:
            return key


def rollout(args, wall, hand, action, max_tag_age, next_frame, clock_ns, detect, eye, records, round_no,
            initial_pose=None, tcp_from_demo_tcp=None, teleop=None):
    drives_arm = teleop is None and not args.gripper_only
    recent, timeline, pending = deque(maxlen=8), deque(maxlen=32), deque(maxlen=8)
    delay = (args.camera_latency_ms or 0) / 1000
    tag, tag_received_at = None, -math.inf
    last_stamp = -1
    previous = wall.start if initial_pose is None else initial_pose
    last_command = last_step = -math.inf
    lag_started = None
    commands = 0
    action_chunk = deque()
    chunk_anchor = None
    chunk_id = chunk_step = 0
    use_tag = max_tag_age is not None
    demo_tcp_from_tcp = None if tcp_from_demo_tcp is None else inverse(tcp_from_demo_tcp)
    for index in range(args.steps):
        time.sleep(max(0., last_step + PERIOD_S - time.monotonic()))
        last_step = time.monotonic()
        if args.execute:
            key = terminal_key(0)
            if key is not None:
                return key
            hand.renew()
        state = hand.request("state") if args.execute else hand.action("read_feedback")
        ticks = hand.checked(state, args.execute)
        t0 = clock_ns()
        desk = None if args.gripper_only else robot_pose(args.robot)
        stamp = (t0 + clock_ns()) / 2e9
        if teleop is not None:
            teleop.check()
            wall.check_floor(desk)
        elif args.execute and drives_arm:
            check_observed(wall, desk)
        # Constant TCP pose and orientation cancel in the relative history used by proprio-only models.
        tcp = STATIONARY_TCP if args.gripper_only else desk_to_policy_tcp(desk)
        detected = False
        if use_tag:
            timeline.append((stamp, tcp))
            frame = next_frame(.04)
            if frame is not None and frame[0] > last_stamp:
                last_stamp = frame[0]
                pending.append(frame)
            eligible = None
            while pending and pending[0][0] / 1e9 - delay <= stamp:
                eligible = pending.popleft()
            if eligible is not None:
                received_at = eligible[0] / 1e9
                exposure = received_at - delay
                frame_tcp = tcp_at(timeline, exposure)
                if frame_tcp is not None:
                    hit = detect(eligible)
                    if hit is not None:
                        tag = compose(compose(frame_tcp, eye), hit["camera_from_tag"])
                        tag_received_at = received_at
                        detected = True
        measured_motor_deg = [axis.angle(t) for axis, t in zip(AXES.values(), ticks, strict=True)]
        angles = np.deg2rad(measured_motor_deg)
        # Invert the command offset at feedback so a relative policy does not
        # apply the same closure again every time it replans.
        angles[0] += math.radians(args.close_offset_deg)
        # Match the training dropout feature. The camera delay was already used
        # to pair the detection with the TCP at the estimated exposure time.
        received_age_s = max(0., stamp - tag_received_at)
        model_tcp = tcp if tcp_from_demo_tcp is None else pose_list(compose(pose(tcp), tcp_from_demo_tcp))
        recent.append(Observation(stamp, model_tcp, angles, tag, received_age_s, detected))
        history = observation_history(recent)
        record = {"round": round_no, "step": index,
                  "tag_age_s": received_age_s if tag is not None else None,
                  "estimated_tag_capture_age_s": max(0., stamp - tag_received_at + delay) if tag is not None else None}
        records.append(record)
        if args.output:
            record["observed_desk_tcp"] = desk
            record["observed_motor_deg"] = measured_motor_deg
            record["tag4_base_xyz_m"] = None if tag is None else list(map(float, tag[0]))
        if history is None:
            action_chunk.clear()
            record["status"] = "waiting_for_history"
            continue
        if use_tag and received_age_s > max_tag_age:
            action_chunk.clear()
            record["status"] = "waiting_for_tag"
            continue
        if args.execute and drives_arm:
            mm, degrees = pose_error(previous, desk)
            max_mm, max_degrees = POLICY_TRACKING_LIMIT
            if mm > max_mm or degrees > max_degrees:
                action_chunk.clear()
                now = time.monotonic()
                lag_started = now if lag_started is None else lag_started
                if now - lag_started >= TRACKING_WAIT_S:
                    raise RuntimeError(f"Policy tracking: TCP error {mm:.2f} mm, {degrees:.2f}° "
                                       f"(allowed {max_mm:g} mm, {max_degrees:g}°)")
                record["status"] = "waiting_for_tcp"
                continue
        lag_started = None
        base = previous
        if not args.execute and drives_arm:
            base, _ = wall.goal(desk, wall.start, max_step_m=math.inf, max_step_rad=math.pi)
        if not action_chunk:
            chunk_anchor = history[-1]
            predictions = np.atleast_2d(action(observation_vector(history, max_tag_age)))
            if predictions.ndim != 2 or predictions.shape[1] != 10 or not len(predictions) or not np.isfinite(predictions).all():
                raise RuntimeError("Policy predicted an invalid action chunk")
            action_chunk.extend(predictions)
            chunk_id += 1
            chunk_step = 1
        # Every goal in the chunk is relative to the observation that produced it.
        if drives_arm:
            target, goals, limits = policy_targets(chunk_anchor, action_chunk[0], wall, base, demo_tcp_from_tcp,
                                                   close_offset_deg=args.close_offset_deg)
        else:
            target = None
            goals, clipped = motor_goals(np.degrees(chunk_anchor.motors_rad + action_chunk[0][6:]),
                                         close_offset_deg=args.close_offset_deg)
            limits = {"workspace_clipped": None, "motor_limits_clipped": clipped}
        record.update(limits, tcp_goal=target, motor_goal_ticks=goals.tolist(), chunk_id=chunk_id, chunk_step=chunk_step)
        if args.execute:
            time.sleep(max(0., last_command + PERIOD_S - time.monotonic()))
            key = terminal_key(0)
            if key is not None:
                record["status"] = "interrupted_by_key"
                return key
            if use_tag and clock_ns() / 1e9 - tag_received_at > max_tag_age:
                action_chunk.clear()
                record["status"] = "tag_expired_before_command"
                continue
            hand.move(goals)
            if drives_arm:
                check_observed(wall, robot_pose(args.robot))
                last_command = time.monotonic()
                send_left_pose(args.robot, target)
                previous = target
            else:
                last_command = time.monotonic()
            record["status"] = "commanded"
        else:
            record["status"] = "preview"
        action_chunk.popleft()
        chunk_step += 1
        commands += 1
        if args.output and target is not None:
            record["target_tcp_delta_base_mm"] = ((np.asarray(target[:3]) - desk[:3]) * 1000).tolist()
        print(json.dumps({key: record[key] for key in (
            "round", "step", "chunk_id", "chunk_step", "tag_age_s", "estimated_tag_capture_age_s", "status",
            "tcp_goal", "motor_goal_ticks",
            "workspace_clipped", "motor_limits_clipped",
        )}, allow_nan=False), flush=True)
    if not commands:
        detail = "태그 ID 4 가시성과 카메라 시간" if use_tag else "TCP와 모터 관측 이력"
        print(f"정책 목표가 생성되지 않았어요. {detail}을 확인하세요.", flush=True)
    return "done"


def run(args, wall, start_ticks, action, max_tag_age, calibration, summary):
    from tools.calibrate_robot_gopro import write_json

    eye = detect = None
    tcp_from_demo_tcp = None
    if max_tag_age is None:
        stream = nullcontext((None, time.monotonic_ns))
    else:
        if importlib.util.find_spec("apriltag") is None:
            sys.path.insert(0, "/tmp/cs577-apriltag3-python-build")
        eye = pose(calibration["tcp_from_gopro_optical"])
        if args.match_demo_camera:
            handheld_eye = tcp_from_camera(HANDHELD_URDF, "handheld_root")
            tcp_from_demo_tcp = compose(eye, inverse(handheld_eye))
        camera = {**calibration["camera"], "tag_id": 4, "tag_edge_m": .009}
        matrix, distortion = (np.asarray(camera[name]) for name in ("matrix", "distortion"))
        detector = make_detector("apriltag3")

        def detect(frame):
            return detect_frame(frame, detector, camera, matrix, distortion)

        stream = camera_stream(args.gopro, args.existing_camera)

    hand = GripperReplay(args.controller, tuple(AXES.values()))
    records, resets = [], []
    arming_attempted = False
    teleop = None
    failure = cleanup_error = None

    def save_log():
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, {**summary, "resets": resets, "steps": records,
                                     "failure": failure, "gripper_cleanup_error": cleanup_error})

    try:
        with stream as (next_frame, clock_ns):
            if not args.execute:
                rollout(args, wall, hand, action, max_tag_age, next_frame, clock_ns, detect, eye, records, 1,
                        tcp_from_demo_tcp=tcp_from_demo_tcp)
                return
            if args.gripper_only:
                print("Enter로 현재 각도에서 손가락 정책 1회 실행 · q + Enter로 종료", flush=True)
                key = None
                while key is None:
                    key = terminal_key(.1)
                if key == "enter":
                    arming_attempted = True
                    hand.enable(args.rpm)
                    rollout(args, wall, hand, action, max_tag_age, next_frame, clock_ns, detect, eye, records, 1)
                return
            wall.check_floor(robot_pose(args.robot))
            if args.spacemouse_arm:
                step = partial(left_eef_step, yaw_only=True, linear_m_per_s=SPACEMOUSE_LINEAR_MM_S / 1000,
                               angular_rad_per_s=math.radians(SPACEMOUSE_YAW_DEG_S))
                teleop = LeftTeleop(args.robot, args.drb_root, step=step, bound_goal=partial(bound_manual_goal, wall))
            else:
                arming_attempted = True
                hand.enable(args.rpm)
            round_no = 1
            while True:
                if teleop is None:
                    initial = robot_pose(args.robot)
                    reset = {"round": round_no, "from_desk_tcp": initial}
                    resets.append(reset)
                    reached = reset_to_mean(args.robot, wall, hand, start_ticks, initial)
                    reset["observed_desk_tcp"] = reached
                    print(f"[{round_no}] 데모 평균 시작 위치에 도착했습니다.", flush=True)
                    initial_pose = wait_to_start(args.robot, wall, hand)
                    if initial_pose is None:
                        break
                else:
                    if wait_manual_start(teleop, hand if arming_attempted else None) == "quit":
                        break
                    with teleop.paused():
                        teleop.check()
                        if not arming_attempted:
                            arming_attempted = True
                            hand.enable(args.rpm)
                        hand.settle(start_ticks, lambda: wall.check_floor(robot_pose(args.robot)))
                    initial_pose = robot_pose(args.robot)
                mode = "손가락 정책" if teleop is not None else "정책"
                print(f"{mode} 실행 · Enter로 이번 회차 종료 · q + Enter로 전체 종료", flush=True)
                result = rollout(args, wall, hand, action, max_tag_age, next_frame, clock_ns, detect, eye,
                                 records, round_no, initial_pose, tcp_from_demo_tcp, teleop)
                save_log()
                if result == "quit":
                    break
                round_no += 1
    except (Exception, KeyboardInterrupt) as exc:
        failure = str(exc) or type(exc).__name__
        raise
    finally:
        try:
            if teleop is not None:
                teleop.close()
        finally:
            try:
                if arming_attempted:
                    hand.finish()
            except (Exception, KeyboardInterrupt) as exc:
                cleanup_error = str(exc) or type(exc).__name__
                if failure is None:
                    raise
            finally:
                save_log()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", help="Left Franka HTTP server")
    parser.add_argument("--controller", default="http://127.0.0.1:8766")
    parser.add_argument("--gopro", default="172.27.161.51")
    parser.add_argument("--existing-camera", action="store_true", help="Subscribe to an existing GoPro ROS stream")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--board-alignment", type=Path, default=DEFAULT_BOARD_ALIGNMENT,
                        help="Latest robot-base pose of the board's tag ID 5")
    parser.add_argument("--diffusion-policy-source", "--umi", type=Path,
                        default=ROOT.parents[1] / "policy_sources/diffusion_policy",
                        help="Checkout of https://github.com/real-stanford/diffusion_policy")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--min-base-z", type=float, help="Raise the default demo-derived TCP floor (robot base metres)")
    parser.add_argument("--camera-latency-ms", type=float, help="Measured capture-to-receive delay of this GoPro stream")
    parser.add_argument("--match-demo-camera", action="store_true",
                        help="Use the handheld training frame for the same observed camera view")
    parser.add_argument("--rpm", type=float, default=100)
    parser.add_argument("--close-offset-deg", type=float, default=0.0,
                        help="Close ID 1 by this many degrees relative to the learned angles")
    parser.add_argument("--steps", type=int, default=100, help="Maximum policy cycles per round")
    parser.add_argument("--action-steps", type=int, default=1, help="Number of steps to execute before replanning")
    arm_mode = parser.add_mutually_exclusive_group()
    arm_mode.add_argument("--spacemouse-arm", action="store_true", help="Control left-arm XYZ and yaw manually; policy controls fingers")
    arm_mode.add_argument("--gripper-only", action="store_true",
                          help="Keep the arm fixed and run a proprio-only policy from the current finger angles")
    parser.add_argument("--spacemouse-extra-down-mm", type=float, default=0.0,
                        help="Allow this much additional downward SpaceMouse travel below the demo TCP floor")
    parser.add_argument("--drb-root", type=Path, default=Path.home() / "drb_ws/IsaacSim-Hil-Serl")
    parser.add_argument("--workspace-only", action="store_true", help="Print the all-demo walls and mean start")
    parser.add_argument("--execute", action="store_true", help="Repeatedly reset to the mean start and run on Enter")
    parser.add_argument("--output", type=Path, help="Save observations and clamped commands")
    args = parser.parse_args()
    if args.steps < 1 or args.action_steps < 1 or not MIN_RPM <= args.rpm <= MAX_RPM:
        parser.error("Use positive steps and a valid gripper RPM")
    if not math.isfinite(args.close_offset_deg) or args.close_offset_deg < 0:
        parser.error("--close-offset-deg must be finite and nonnegative")
    if args.camera_latency_ms is not None and not 0 <= args.camera_latency_ms < math.inf:
        parser.error("Camera latency must be finite and nonnegative")
    if not (args.workspace_only or args.gripper_only) and not args.robot:
        parser.error("--robot is required for live sensor preview and execution")
    if args.execute and args.workspace_only:
        parser.error("--execute is incompatible with --workspace-only")
    if args.spacemouse_arm and not args.execute:
        parser.error("--spacemouse-arm requires --execute")
    if not math.isfinite(args.spacemouse_extra_down_mm) or args.spacemouse_extra_down_mm < 0:
        parser.error("--spacemouse-extra-down-mm must be finite and nonnegative")
    if args.spacemouse_extra_down_mm and not (args.spacemouse_arm or args.workspace_only):
        parser.error("--spacemouse-extra-down-mm requires --spacemouse-arm or --workspace-only")
    if args.execute and not sys.stdin.isatty():
        parser.error("--execute requires a terminal for the Enter and q controls")
    try:
        calibration = json.loads(args.calibration.read_text())
        alignment = json.loads(args.board_alignment.read_text())
        board = pose(alignment["base_from_tag_using_prior_camera_calibration"])
        eye = pose(calibration["tcp_from_gopro_optical"])
        demo, start, fingers, tag_rows = demo_reference(args.dataset, board, eye, HANDHELD_URDF)
        wall = WorkspaceWall(start, demo, args.min_base_z, extra_down_m=args.spacemouse_extra_down_mm / 1000)
        start_ticks, _ = motor_goals(fingers, close_offset_deg=args.close_offset_deg)
        summary = {
            "episodes": len(tag_rows), "samples": len(demo), "board_alignment": str(args.board_alignment),
            "camera_latency_ms": args.camera_latency_ms,
            "match_demo_camera": args.match_demo_camera,
            "tracking_limits_mm_deg": {
                "reset_transit": RESET_TRANSIT_LIMIT, "reset_arrival": RESET_ARRIVAL_LIMIT,
                "policy": POLICY_TRACKING_LIMIT,
            },
            "workspace": wall.bounds(), "mean_start_desk_tcp": wall.start,
            "close_offset_deg": args.close_offset_deg,
            "spacemouse_extra_down_mm": args.spacemouse_extra_down_mm,
            "mean_start_motor_deg": fingers.tolist(), "mean_start_motor_ticks": start_ticks.tolist(),
            "commanded_start_motor_deg": [axis.angle(t) for axis, t in zip(AXES.values(), start_ticks, strict=True)],
            "first_tag_rows_after_start": {episode: row for episode, row in tag_rows.items() if row},
        }
        if args.workspace_only:
            print(json.dumps(summary, indent=2), flush=True)
            return
        action, max_tag_age = load_policy(args.policy, args.diffusion_policy_source, args.device,
                                          action_steps=args.action_steps)
        if args.gripper_only and max_tag_age is not None:
            parser.error("--gripper-only requires a proprio-only checkpoint")
        summary["policy"] = str(args.policy)
        summary["action_steps"] = args.action_steps
        summary["arm_control"] = "spacemouse_xyz_yaw" if args.spacemouse_arm else "policy"
        if args.gripper_only:
            summary["arm_control"] = "fixed"
            summary["tcp_observation"] = "stationary relative pose assumed"
        summary["uses_screw_tag"] = max_tag_age is not None
        if max_tag_age is None:
            summary["camera_latency_ms"] = None
            summary["match_demo_camera"] = False
        elif args.execute and args.camera_latency_ms is None:
            parser.error("A tag-based policy requires --camera-latency-ms with --execute")
        print(json.dumps(summary, indent=2), flush=True)
        signal.signal(signal.SIGTERM, interrupted)
        run(args, wall, start_ticks, action, max_tag_age, calibration, summary)
    except (ImportError, KeyError, OSError, RuntimeError, ValueError, KeyboardInterrupt) as exc:
        parser.exit(1, f"{parser.prog}: {exc or 'interrupted'}\n")


if __name__ == "__main__":
    main()
