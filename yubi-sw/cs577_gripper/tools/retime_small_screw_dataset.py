"""Stretch fast Small Screw demo intervals for proprio-only policy training."""

import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.gripper_observation import ABSOLUTE_REFERENCE, MOTOR_IDS  # noqa: E402
from tools.gripper_control import MAX_RPM, MIN_RPM  # noqa: E402
from tools.replay_small_screw_finger import DEFAULT_DATASET  # noqa: E402


def motor_speeds_rpm(states, fps):
    return np.abs(np.diff(states[:, 7:], axis=0)) * (60 * fps / (2 * np.pi))


def retime_states(states, fps, max_rpm):
    """Split each interval just enough to stay under the shared motor speed cap."""
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != 11 or len(states) < 2 or not np.isfinite(states).all():
        raise ValueError("Expected a finite trajectory with TCP xyz, quaternion and four motor angles")
    speeds = motor_speeds_rpm(states, fps)
    counts = np.ceil(speeds.max(axis=1) / max_rpm).astype(int).clip(min=1)
    source_rows = np.r_[0, np.cumsum(counts)]
    if source_rows[-1] == len(states) - 1:
        return states, source_rows

    # Each original frame stays on the fixed-rate grid. The whole pose and all
    # motor angles follow the same interpolation fraction within each interval.
    times = np.arange(source_rows[-1] + 1)
    retimed = np.empty((len(times), states.shape[1]), dtype=states.dtype)
    for column in (0, 1, 2, 7, 8, 9, 10):
        retimed[:, column] = np.interp(times, source_rows, states[:, column])
    retimed[:, 3:7] = Slerp(source_rows, Rotation.from_quat(states[:, 3:7]))(times).as_quat()
    retimed[source_rows] = states
    return retimed, source_rows


def retime_dataset(source, output, max_rpm):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    meta = json.loads((source / "dataset.json").read_text())
    fps = meta["fps"]
    gripper = meta["gripper_observation"]
    if fps != 30 or (gripper["reference"], gripper["motor_ids"], gripper["joint_units"]) != (
            ABSOLUTE_REFERENCE, list(MOTOR_IDS), "radians"):
        raise ValueError("Expected 30 Hz demos with absolute motor radians in Dynamixel ID order")

    archive_path = source / "episodes.npz"
    trajectories = {}
    episodes = []
    with np.load(archive_path, allow_pickle=False) as archive:
        for key in sorted(key for key in archive.files if key.endswith("/state")):
            states = archive[key].astype(np.float64)
            rows, source_rows = retime_states(states, fps, max_rpm)
            before = motor_speeds_rpm(states, fps)
            after = motor_speeds_rpm(rows, fps)
            if after.max() > max_rpm + 1e-9:
                raise RuntimeError(f"{key}: retimed trajectory exceeds {max_rpm:g} rpm")
            trajectories[key] = rows
            episodes.append({
                "episode": key.split("/", 1)[0],
                "state_key": key,
                "original_rows": len(states),
                "retimed_rows": len(rows),
                "inserted_rows": len(rows) - len(states),
                "stretched_intervals": int(np.count_nonzero(np.diff(source_rows) > 1)),
                "original_peak_rpm_by_motor": before.max(axis=0).tolist(),
                "retimed_peak_rpm_by_motor": after.max(axis=0).tolist(),
            })
    if not episodes:
        raise ValueError(f"No state trajectories in {archive_path}")

    # Tag measurements and their ages describe the original camera timeline.
    for field in ("tag_detector", "tag_ids", "tag_edge_mm", "tag_pose_frame", "tag_mount_source", "max_tag_age_s"):
        meta.pop(field, None)
    meta["episodes"] = episodes
    summary = {
        "source": str(archive_path.resolve()),
        "motor_speed_limit_rpm": max_rpm,
        "fps": fps,
        "episodes": len(episodes),
        **{field: sum(e[field] for e in episodes) for field in (
            "original_rows", "retimed_rows", "inserted_rows", "stretched_intervals",
        )},
        **{field: np.max([e[field] for e in episodes], axis=0).tolist() for field in (
            "original_peak_rpm_by_motor", "retimed_peak_rpm_by_motor",
        )},
    }
    meta["retiming"] = summary
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        dataset = Path(temporary) / "dataset"
        dataset.mkdir()
        np.savez_compressed(dataset / "episodes.npz", **trajectories)
        (dataset / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n")
        dataset.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rpm", type=float, default=MAX_RPM)
    args = parser.parse_args()
    if not math.isfinite(args.rpm) or not MIN_RPM <= args.rpm <= MAX_RPM:
        parser.error(f"--rpm must be between {MIN_RPM:g} and {MAX_RPM:g}")
    try:
        summary = retime_dataset(args.source, args.output, args.rpm)
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
