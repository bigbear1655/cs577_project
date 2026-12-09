"""Replay observed Small Screw insertion strokes on the rigid-finger Franka in MuJoCo.

The handheld has unmeasured passive fingertip joints. The robot instead closes
its parallel jaws and rotates its wrist around the screw axis. The recorded
opening cycles and AprilTag heights determine the stroke progression. Only arm
and gripper actuators are commanded. The screw moves through simulated contact.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import shutil
import sys

import mujoco
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import isotonic_regression
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.gripper_control import AXES  # noqa: E402
from tools.replay_small_screw_mujoco import (  # noqa: E402
    DATASET, FPS, GALLERY, load_episodes, motor_rack_mapping, output_report, read_fingertip_fit,
    render_video, simulate, targets_from_motor_angles,
)
from tools.sim_small_screw import ENGAGED_LENGTH_M, LEAD_M, OUTPUT  # noqa: E402

SCENE = OUTPUT / "cad_profile/scene.xml"
TAGGED = DATASET / "dataset_encoder_video_calibrated/episodes.npz"
MOTION = DATASET / "dataset_encoder_video_calibrated_100rpm/episodes.npz"
FINGERTIP_FIT = OUTPUT / "fingertip_calibration/archived_hardware/fit.json"

WRIST_STROKE_DEG = 100.
PAD_CENTER_BELOW_HEAD_M = .003
FINAL_SEATING_TURN_M = .0003
FINGERTIP_EXTENSION_M = .006
RACK_OPEN_M = -.015
RACK_CLOSED_M = -.004


def observed_strokes(episode, initial_lift):
    """Allocate inward turns to the recorded opening cycles using the tag heights."""
    rows = episode["screw_observation_rows"]
    height = episode["screw_observation_z_m"]
    timeline_end = len(episode["motors_rad"]) - 1
    if len(rows) < 3 or not np.isfinite(height).all():
        raise ValueError(f"{episode['episode']}: expected multiple valid screw tag observations")
    stable = median_filter(height, size=7, mode="nearest")
    stable = isotonic_regression(stable, increasing=False).x
    # The last tagged height is the reference for a seated demo. Keep the
    # original calibrated starting lift in MuJoCo, including for late tag sightings.
    late = episode["late_screw_z_m"]
    datum = np.median(stable[-8:]) if late is None else late
    head_lift = np.clip(stable - datum, 0., initial_lift)
    time_nodes = np.r_[-1, rows, timeline_end + 1]
    lifts = np.r_[initial_lift, head_lift, 0.]
    width_deg = median_filter(np.rad2deg(episode["motors_rad"][:, 0]), size=5, mode="nearest")
    openings, _ = find_peaks(width_deg, prominence=8., distance=FPS // 3)
    sections = np.r_[0, openings, timeline_end]
    levels = np.minimum.accumulate(np.interp(sections, time_nodes, lifts))
    levels[0], levels[-1] = initial_lift, 0.

    targets = [initial_lift]
    events = [0]
    for frame, level in zip(sections[1:-1], levels[1:-1], strict=True):
        if targets[-1] - level >= .00015 and level > .00015:
            targets.append(float(level))
            events.append(int(frame))
    targets.append(0.)
    events.append(timeline_end)

    max_travel = LEAD_M * WRIST_STROKE_DEG / 360
    for start, end, first, last in zip(targets[:-1], targets[1:], events[:-1], events[1:], strict=True):
        count = int(np.ceil((start - end) / max_travel))
        if count == 0:
            continue
        distances = np.linspace(start, end, count + 1)
        source_frames = np.linspace(first, last, count + 1)
        yield from zip(distances[:-1], distances[1:], source_frames[:-1], source_frames[1:], strict=True)


class Trajectory:
    def __init__(self, position, rotation, motors):
        self.positions = [np.asarray(position, dtype=float)]
        self.rotations = [rotation]
        self.motors = [np.asarray(motors, dtype=float)]
        self.phase = ["recorded_start"]
        self.source_rows = [0.]

    def append(self, position, rotation, motors, seconds, phase, source_row):
        start = self.positions[-1]
        previous = self.motors[-1]
        source_start = self.source_rows[-1]
        rotation_start = self.rotations[-1]
        rotation_delta = (rotation * rotation_start.inv()).as_rotvec()
        frames = max(1, int(np.ceil(seconds * FPS)))
        for frac in np.linspace(0., 1., frames + 1)[1:]:
            u = frac * frac * (3 - 2 * frac)
            self.positions.append(start + u * (position - start))
            self.rotations.append(Rotation.from_rotvec(u * rotation_delta) * rotation_start)
            self.motors.append(previous + u * (motors - previous))
            self.phase.append(phase)
            self.source_rows.append(source_start + frac * (source_row - source_start))


def retarget_episode(episode, model, fingertip_reference):
    screw = model.body("small_screw").pos.copy()
    initial_lift = float(np.clip(episode["screw_start_m"] - screw[2], 0., ENGAGED_LENGTH_M))
    if initial_lift < .002:
        raise ValueError(f"{episode['episode']}: insufficient measured screw lift for a threading replay")

    references, origins, slopes, _ = motor_rack_mapping(model, fingertip_reference)
    original_motors = episode["motors_rad"][0]
    open_motors = references + (np.array([RACK_OPEN_M, 0., FINGERTIP_EXTENSION_M, FINGERTIP_EXTENSION_M])
                                - origins) / slopes
    closed_motors = open_motors.copy()
    closed_motors[0] = references[0] + (RACK_CLOSED_M - origins[0]) / slopes[0]
    limits = np.deg2rad([[axis.low, axis.high] for axis in AXES.values()])
    for endpoint in (open_motors, closed_motors, original_motors):
        if np.any(endpoint < limits[:, 0] - 1e-6) or np.any(endpoint > limits[:, 1] + 1e-6):
            raise ValueError(f"{episode['episode']}: motor target exceeds the controller's angle limits")

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_kinematics(model, data)
    finger_axes = [data.xaxis[model.joint(f"{side}_tip").id] for side in ("L", "R")]
    if not np.allclose(*finger_axes, atol=1e-4):
        raise ValueError("Cannot offset both fingertip extensions with a single TCP translation")
    slide_axis_local = data.site("desk_tcp").xmat.reshape(3, 3).T @ finger_axes[0]
    roll = Rotation.from_euler("x", 180, degrees=True)
    # Retain the recorded grasp orientation about the screw axis, while
    # aligning the direction of approach with the threaded bore.
    start_rotation = Rotation.from_quat(episode["quats"][0])
    direction = start_rotation.apply([1., 0., 0.])
    neutral_yaw = float(np.degrees(np.arctan2(direction[1], direction[0])))

    def pose_at(lift, yaw, clearance=0.):
        rotation = Rotation.from_euler("z", yaw, degrees=True) * roll
        center = screw + [0., 0., lift - PAD_CENTER_BELOW_HEAD_M + clearance]
        return center - rotation.apply(slide_axis_local * FINGERTIP_EXTENSION_M), rotation

    plan = Trajectory(episode["xyz"][0], start_rotation, original_motors)
    home_yaw = neutral_yaw + WRIST_STROKE_DEG / 2
    transit_pos, orientation = pose_at(initial_lift, home_yaw, clearance=.022)
    # Lift the recorded start before moving laterally over the fixture.
    raised = episode["xyz"][0].copy()
    raised[2] = max(raised[2], transit_pos[2])
    plan.append(raised, start_rotation, open_motors, .45, "lift_to_clear", 0.)
    plan.append(transit_pos, orientation, open_motors, .65, "align", 0.)
    target, rotation = pose_at(initial_lift, home_yaw)
    plan.append(target, rotation, open_motors, .55, "approach", 0.)

    strokes = list(observed_strokes(episode, initial_lift))
    for index, (upper, lower, first, last) in enumerate(strokes):
        target, rotation = pose_at(upper, home_yaw)
        plan.append(target, rotation, closed_motors, .45, "grasp", first)
        travel = upper - lower
        turn = 360 * travel / LEAD_M
        target, rotation = pose_at(lower, home_yaw - turn)
        duration = max(.7, turn / 82, (last - first) / FPS)
        plan.append(target, rotation, closed_motors, duration, "turn", last)
        if index == len(strokes) - 1:
            # A small final wrist turn against the physical stop checks seating.
            # The height target stops at the CAD contact plane.
            target, rotation = pose_at(0., home_yaw - turn - 360 * FINAL_SEATING_TURN_M / LEAD_M)
            plan.append(target, rotation, closed_motors, .55, "seat", last)
            plan.append(target, rotation, closed_motors, .4, "hold", last)
        plan.append(plan.positions[-1], plan.rotations[-1], open_motors, .45, "release", last)
        if index < len(strokes) - 1:
            target, rotation = pose_at(lower, home_yaw)
            plan.append(target, rotation, open_motors, max(.55, turn / 125), "reset_wrist", last)
    final_position = plan.positions[-1] + [0., 0., .022]
    plan.append(final_position, plan.rotations[-1], open_motors, .55, "withdraw", strokes[-1][-1])
    new_episode = {**episode, "xyz": np.array(plan.positions),
                   "quats": np.array([rotation.as_quat() for rotation in plan.rotations]),
                   "motors_rad": np.array(plan.motors)}
    goal_rack = targets_from_motor_angles(model, np.array([open_motors, closed_motors]), fingertip_reference)
    if not np.allclose(goal_rack[:, 2:], FINGERTIP_EXTENSION_M, atol=1e-6):
        raise RuntimeError("The simulated rack clipped a fingertip target")
    return new_episode, plan, len(strokes)


def run_episode(episode, scene, fingertip_reference, output):
    model = mujoco.MjModel.from_xml_path(str(scene.resolve()))
    target, plan, count = retarget_episode(episode, model, fingertip_reference)
    report, trace = simulate(model, target, fingertip_reference)
    report.update({"alignment": "tracked-board", "replay_mode": "contact_retargeted", "wrist_strokes": count,
                   "max_tcp_correction_at_start_mm": float(np.linalg.norm(target["xyz"][0]-episode["xyz"][0])*1000)})
    trace.update(source_row=np.array(plan.source_rows), phase=np.array(plan.phase))
    subdir = output / f"episode_{episode['number']:02d}"
    subdir.mkdir(parents=True, exist_ok=True)
    (subdir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(subdir / "trace.npz", **trace)
    print(f"{episode['number']:2d} · {count} turns/strokes · dual {report['dual_contact_s']:.2f} s"
          f" · remaining {report['end_lift_mm']:.2f} mm · seated {report['seated']}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--episode", type=int)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--tagged", type=Path, default=TAGGED)
    parser.add_argument("--motion", type=Path, default=MOTION)
    parser.add_argument("--fingertip-fit", type=Path, default=FINGERTIP_FIT)
    parser.add_argument("--output", type=Path, default=OUTPUT / "replays/contact_retargeted")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--videos", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    model = mujoco.MjModel.from_xml_path(str(args.scene.resolve()))
    board_pose = model.numeric("world_from_board_tag").data.tolist()
    fingertip_reference = read_fingertip_fit(args.fingertip_fit)
    episodes = load_episodes(args.tagged, args.motion, tracked_board=True, board_tag_pose=board_pose)
    if args.episode is not None and not 1 <= args.episode <= len(episodes):
        parser.error(f"--episode must be between 1 and {len(episodes)}")
    selected = episodes if args.all else [episodes[args.episode-1]]
    execute = partial(run_episode, scene=args.scene, fingertip_reference=fingertip_reference, output=args.output)
    if len(selected) == 1 or args.jobs == 1:
        reports = [execute(episode) for episode in selected]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            reports = list(pool.map(execute, selected))
    output_report(args.output, reports, "tracked-board", board_pose)
    if args.videos:
        shutil.copyfile(GALLERY, args.output / "index.html")
        for report in reports:
            number = report["number"]
            subdir = args.output / f"episode_{number:02d}"
            with np.load(subdir / "trace.npz", allow_pickle=False) as saved:
                render_video(model, dict(saved), subdir / "replay.mp4", number, width=560, height=350, frame_stride=3)
    print(f"{sum(report['seated'] for report in reports)}/{len(reports)} seated", flush=True)


if __name__ == "__main__":
    main()
