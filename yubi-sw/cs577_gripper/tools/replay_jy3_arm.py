"""Replay the JY_3 demo TCP and four gripper motors with a shared retiming."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.gripper_control import AXES, MAX_RPM, MIN_RPM, TICKS_PER_DEGREE
from tools.replay_jy3_finger import DATASET
from tools.replay_small_screw_arm import MAX_DEG_S, MAX_MM_S, Workspace, execute, relative_to, robot_pose, write_report
from tools.replay_small_screw_finger import interrupted


DEFAULT_POSES = DATASET.with_name("small_unscrew_and_place_JY_3_tcp_observations") / "tcp_observations.npz"
DEFAULT_ENCODERS = DATASET.with_name("small_unscrew_and_place_JY_3_encoder_grasp75_ep030")
SOURCE_HZ = 10


def load_trajectory(pose_archive, encoder_dir, episode_number, *, include_timing=False):
    from cs577_gripper.export_lerobot import Sample, fit_clock

    with np.load(encoder_dir / "encoders.npz", allow_pickle=False) as archive:
        episodes = archive["episode_ids"]
        if not 1 <= episode_number <= len(episodes):
            raise ValueError(f"Select an episode from 1 to {len(episodes)}")
        episode = str(episodes[episode_number - 1])
        start, stop = archive["episode_offsets"][episode_number - 1:episode_number + 1]
        source = archive["source_time_ns"][start:stop]
        received = archive["receive_time_ns"][start:stop]
        key = "grasp_target_angles_deg" if "grasp_target_angles_deg" in archive else "command_angles_deg"
        angles = archive[key][start:stop].astype(float)
        anchors = (archive["grasp_anchor_rows"] if "grasp_anchor_rows" in archive
                   else np.empty(0, dtype=np.int64))
        anchors = anchors[(anchors >= start) & (anchors < stop)] - start
    with np.load(pose_archive, allow_pickle=False) as archive:
        prefix = episode + "/"
        epoch = int(archive[prefix + "host_epoch_ns"])
        tcp = archive[prefix + "pico_from_tcp"].astype(float)
        # The JY_3 export maps the PICO clock to the encoder clock using
        # GoPro–PICO 760 ms minus GoPro–Teensy 735 ms.
        pico_time = archive[prefix + "pico_clock_s"] + .025
    samples = [Sample(int(s), int(r), "", None) for s, r in zip(source, received, strict=True)]
    if (len(tcp) < 2 or len(samples) < 2 or np.any(np.diff(source) <= 0)
            or np.any(np.diff(pico_time) <= 0)):
        raise ValueError("Expected ordered PICO and encoder samples")
    bounds = np.array([(axis.low, axis.high) for axis in AXES.values()])
    if (angles.shape != (len(samples), len(AXES)) or not np.isfinite(angles).all()
            or np.any((angles < bounds[:, 0]) | (angles > bounds[:, 1]))):
        raise ValueError("Recorded gripper targets exceed the motor limits")
    motor_time = fit_clock(samples, epoch)
    first, last = max(pico_time[0], motor_time[0]), min(pico_time[-1], motor_time[-1])
    if last <= first or np.any((motor_time[anchors] < first) | (motor_time[anchors] > last)):
        raise ValueError("PICO and encoders do not cover the requested grasp waypoints")
    gaps = np.diff(pico_time)
    steps = np.linalg.norm(np.diff(tcp[:, :3], axis=0), axis=1) * 1000
    if gaps.max() > .1 or steps.max() > 35:
        raise ValueError(f"PICO contains a tracking gap or jump ({gaps.max()*1000:.1f} ms, {steps.max():.1f} mm)")
    rotation = Rotation.from_quat(tcp[:, 3:])
    grid = np.unique(np.r_[np.arange(first, last, 1 / SOURCE_HZ), last, motor_time[anchors]])
    xyz = np.column_stack([np.interp(grid, pico_time, column) for column in tcp[:, :3].T])
    poses = np.c_[xyz, Slerp(pico_time, rotation)(grid).as_quat()]
    joints = np.column_stack([np.interp(grid, motor_time, column) for column in angles.T])
    metrics = {
        "synchronized_duration_s": float(last - first),
        "raw_pico_max_xyz_step_mm": float(steps.max()),
        "raw_pico_max_rotation_step_deg": float(np.rad2deg((rotation[:-1].inv() * rotation[1:]).magnitude()).max()),
        "grasp_waypoints": len(anchors),
    }
    if include_timing:
        return episode, poses, joints, metrics, grid, epoch, motor_time[anchors]
    return episode, poses, joints, metrics


def retime(poses, joints, hz, trajectory_rpm, *, linear_mm_s=MAX_MM_S, angular_deg_s=MAX_DEG_S,
           include_phase=False):
    xyz, rotvec = relative_to(poses[0], poses)
    rotation = Rotation.from_rotvec(rotvec)
    rotation_steps = (rotation[:-1].inv() * rotation[1:]).magnitude()
    xyz_steps_mm = np.linalg.norm(np.diff(xyz, axis=0), axis=1) * 1000
    motor_steps = np.max(np.abs(np.diff(joints, axis=0)), axis=1)
    motor_step_limit = 6 * trajectory_rpm / hz - 1 / TICKS_PER_DEGREE
    intervals = np.maximum(1, np.ceil(np.maximum.reduce([
        xyz_steps_mm * hz / linear_mm_s,
        np.rad2deg(rotation_steps) * hz / angular_deg_s,
        motor_steps / motor_step_limit,
    ]))).astype(int)
    phase = np.r_[0., np.concatenate([i + np.arange(1, n + 1) / n for i, n in enumerate(intervals)])]
    source = np.arange(len(xyz))
    positions = np.column_stack([np.interp(phase, source, col) for col in xyz.T])
    rotations = Slerp(source, rotation)(phase).as_rotvec()
    targets = np.column_stack([np.interp(phase, source, col) for col in joints.T])
    ticks = np.column_stack([[axis.target(float(deg)) for deg in col]
                             for axis, col in zip(AXES.values(), targets.T, strict=True)])
    if include_phase:
        return positions, rotations, ticks, phase
    return positions, rotations, ticks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, default=DEFAULT_POSES)
    parser.add_argument("--encoder-dataset", type=Path, default=DEFAULT_ENCODERS)
    parser.add_argument("--episode", type=int, default=30)
    parser.add_argument("--robot")
    parser.add_argument("--controller", default="http://127.0.0.1:8766")
    parser.add_argument("--hz", type=float, default=5)
    parser.add_argument("--rpm", type=float, default=100)
    parser.add_argument("--trajectory-rpm", type=float, default=40)
    parser.add_argument("--min-base-z", type=float)
    anchor = parser.add_mutually_exclusive_group()
    anchor.add_argument("--start-desk-pose", type=float, nargs=7)
    anchor.add_argument("--start-report", type=Path)
    parser.add_argument("--output", type=Path, help="Write the preflight report")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not 0 < args.hz <= 10 or not MIN_RPM <= args.trajectory_rpm <= args.rpm <= MAX_RPM:
        parser.error("Use 0 < Hz ≤ 10 and a trajectory RPM within the motor profile RPM")
    if args.execute and (not args.robot or not args.start_report or args.output):
        parser.error("--execute requires --robot and --start-report")
    try:
        episode, poses, joints, metrics = load_trajectory(args.poses, args.encoder_dataset, args.episode)
        xyz, rotvec, fingers = retime(poses, joints, args.hz, args.trajectory_rpm)
        approved = json.loads(args.start_report.read_text()) if args.start_report else None
        if approved and approved["status"] != "ready":
            raise ValueError("The start report must describe a valid anchored path")
        start = (approved["start_desk_tcp"] if approved else args.start_desk_pose
                 or (robot_pose(args.robot) if args.robot else None))
        floor = args.min_base_z
        if floor is None:
            floor = approved["workspace"]["min_base_z_m"] if approved else .070
        if not math.isfinite(floor):
            raise ValueError("The Z floor must be finite")
        workspace = Workspace(start or [0, 0, 0, 1, 0, 0, 0], xyz, rotvec, floor if start else None)
        report = {
            "episode": episode, "episode_number": args.episode, "finger_mode": "all",
            "command_hz": args.hz, "gripper_rpm": args.rpm, "trajectory_rpm": args.trajectory_rpm,
            "linear_cap_mm_s": MAX_MM_S, "angular_cap_deg_s": MAX_DEG_S,
            "replay_samples": len(xyz), "nominal_duration_s": (len(xyz) - 1) / args.hz,
            "start_desk_tcp": start, "workspace": workspace.bounds(), **metrics,
        }
        report["status"] = "preview_only"
        if start:
            digest = hashlib.sha256(workspace.targets.astype("<f8").tobytes())
            digest.update(fingers.astype("<i8").tobytes())
            report["targets_sha256"] = digest.hexdigest()
            try:
                workspace.check_plan()
            except RuntimeError as exc:
                report.update(status="rejected", reason=str(exc))
                if args.output:
                    write_report(args.output, report)
                raise
            report["status"] = "ready"
        else:
            report["workspace"].pop("base_xyz_min_m")
            report["workspace"].pop("base_xyz_max_m")
        if args.output:
            write_report(args.output, report)
        print(json.dumps(report, indent=2, allow_nan=False), flush=True)
        if args.execute:
            for key in ("episode", "command_hz", "gripper_rpm", "trajectory_rpm", "workspace", "targets_sha256"):
                if report[key] != approved[key]:
                    raise ValueError(f"Replay does not match the reviewed start report: {key}")
            args.dataset = args.encoder_dataset / "encoders.npz"
            signal.signal(signal.SIGTERM, interrupted)
            execute(args, workspace, fingers, report)
    except (ImportError, KeyError, OSError, ValueError, RuntimeError, KeyboardInterrupt) as exc:
        parser.exit(1, f"{parser.prog}: {exc or 'interrupted'}\n")


if __name__ == "__main__":
    main()
