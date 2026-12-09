"""Replay the aligned Small Unscrew and Place JY_3 gripper trajectory."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.gripper_control import AXES, MAX_RPM, MIN_RPM, TICKS_PER_DEGREE  # noqa: E402
from tools.replay_small_screw_finger import interrupted, replay  # noqa: E402


DATASET = Path.home() / "yubi-sw/cs577_gripper/data/small_unscrew_and_place_JY_3_encoder_robot_aligned"
TRACKING_TOLERANCE_DEG = 4.0


def load_commands(dataset, selector, hz, trajectory_rpm):
    meta = json.loads((dataset / "dataset.json").read_text())
    axes = tuple(AXES.values())
    bounds = np.array([(axis.low, axis.high) for axis in axes])
    if (meta["encoder_units"] != "degrees" or meta["motor_ids"] != list(AXES)
            or not np.array_equal(meta["safe_range_deg"], bounds)):
        raise ValueError("The aligned encoder format must match the controller's motor IDs and hard limits")
    with np.load(dataset / "encoders.npz", allow_pickle=False) as data:
        names = data["episode_ids"]
        offsets = data["episode_offsets"]
        if selector.isdecimal() and 1 <= int(selector) <= len(names):
            index = int(selector) - 1
        else:
            matches = np.flatnonzero(names == selector)
            if len(matches) != 1:
                raise ValueError(f"Select an episode ID or a number from 1 to {len(names)}")
            index = int(matches[0])
        start, stop = offsets[index:index+2]
        ns = data["source_time_ns"][start:stop].astype(np.int64)
        targets_key = "grasp_target_angles_deg" if "grasp_target_angles_deg" in data else "command_angles_deg"
        angles = data[targets_key][start:stop].astype(float)
        grasp_rows = data["grasp_anchor_rows"] if "grasp_anchor_rows" in data else np.empty(0, dtype=np.int64)
        grasp_rows = grasp_rows[(grasp_rows >= start) & (grasp_rows < stop)] - start
        episode = str(names[index])
    if (len(ns) < 2 or angles.shape != (len(ns), len(axes))
            or not np.isfinite(angles).all() or np.any(np.diff(ns) <= 0)
            or np.any(angles < bounds[:, 0]) or np.any(angles > bounds[:, 1])):
        raise ValueError(f"Invalid or out-of-range JY_3 trajectory: {episode}")

    source_time = (ns - ns[0]) / 1e9
    grid = np.arange(np.ceil(source_time[-1] * hz) + 1) / hz
    # A brief grasp can otherwise fall between two consecutive replay samples.
    grid = np.union1d(grid, source_time[grasp_rows])
    commands = np.column_stack([np.interp(grid, source_time, values) for values in angles.T])
    # Reserve one tick of the per-step speed budget for command rounding.
    max_step_deg = trajectory_rpm * 6 / hz - 1 / TICKS_PER_DEGREE
    steps = np.ceil(np.max(np.abs(np.diff(commands, axis=0)), axis=1) / max_step_deg).astype(int)
    rows = np.r_[0, np.cumsum(np.maximum(steps, 1))]
    retimed = [np.interp(np.arange(rows[-1] + 1), rows, values) for values in commands.T]
    ticks = np.column_stack([[axis.target(float(value)) for value in values]
                             for axis, values in zip(axes, retimed, strict=True)])
    return episode, index + 1, float(source_time[-1]), meta["sensor_hz"], ticks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--episode", default="1")
    parser.add_argument("--hz", type=float, default=10)
    parser.add_argument("--rpm", type=float, default=40, help="Dynamixel profile speed")
    parser.add_argument("--trajectory-rpm", type=float, default=10, help="retimed target speed cap")
    parser.add_argument("--controller", default="http://127.0.0.1:8766")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not (0 < args.hz <= 30 and MIN_RPM <= args.trajectory_rpm <= args.rpm <= MAX_RPM):
        parser.error("Use 0 < Hz ≤ 30 and a trajectory RPM within the allowed motor profile RPM")
    args.gopro = None
    args.close_offset_deg = 0
    try:
        episode, number, duration, source_hz, ticks = load_commands(
            args.dataset, args.episode, args.hz, args.trajectory_rpm)
        if args.output is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            args.output = args.dataset / "replays" / f"fingers_ep{number:03d}_{stamp}"
        print(f"데모 {number} · {episode} · 원본 {duration:.2f}초 · "
              f"재생 최소 {(len(ticks)-1)/args.hz:.1f}초 / {args.hz:g} Hz", flush=True)
        print(f"모터 프로파일 {args.rpm:g} rpm · 궤적 상한 {args.trajectory_rpm:g} rpm", flush=True)
        for axis, column in zip(AXES.values(), ticks.T, strict=True):
            print(f"ID {axis.id} {axis.name} {axis.angle(column.min()):.2f}–{axis.angle(column.max()):.2f}°",
                  flush=True)
        if args.execute:
            signal.signal(signal.SIGTERM, interrupted)
            replay(args, tuple(AXES.values()), episode, ticks, source_hz, {},
                   tracking_tolerance_deg=TRACKING_TOLERANCE_DEG)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
