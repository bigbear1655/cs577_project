"""Anchor each Small Screw episode's narrowest width to a measured ID 1 grasp."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.gripper_observation import ABSOLUTE_REFERENCE, MOTOR_IDS  # noqa: E402
from tools.gripper_control import AXES  # noqa: E402
from tools.replay_small_screw_finger import DEFAULT_DATASET  # noqa: E402


def calibrate_width(source, output, grasp_ticks):
    axis = AXES[1]
    if not axis.contains(grasp_ticks):
        raise ValueError("The measured ID 1 grasp is outside its hard limits")
    if output.exists():
        raise FileExistsError(output)

    metadata = json.loads((source / "dataset.json").read_text())
    gripper = metadata["gripper_observation"]
    if (gripper["reference"], gripper["motor_ids"], gripper["joint_units"]) != (
            ABSOLUTE_REFERENCE, list(MOTOR_IDS), "radians"):
        raise ValueError("Expected absolute Dynamixel motor radians in ID order")
    width_column = 7 + MOTOR_IDS.index(axis.id)
    with np.load(source / "episodes.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    states = {key: rows for key, rows in arrays.items() if key.endswith("/state")}
    if not states or any(rows.ndim != 2 or rows.shape[1] != 11 or not len(rows)
                         or not np.isfinite(rows[:, width_column]).all() for rows in states.values()):
        raise ValueError("Expected finite Small Screw trajectories with four motor angles")

    episodes = {}
    for key in sorted(states):
        episodes.setdefault(key.split("/", 1)[0], []).append(key)
    grasp_deg = axis.angle(grasp_ticks)
    grasp_rad = np.radians(grasp_deg)
    low, high = np.radians([axis.low, axis.high])
    per_episode = []
    for episode, keys in episodes.items():
        minimum_key = min(keys, key=lambda key: states[key][:, width_column].min())
        minimum_row = int(states[minimum_key][:, width_column].argmin())
        old_min = float(states[minimum_key][minimum_row, width_column])
        old_max = max(float(states[key][:, width_column].max()) for key in keys)
        offset = grasp_rad - old_min
        clipped_rows = 0
        for key in keys:
            width = states[key][:, width_column]
            shifted = width.astype(np.float64) + offset
            clipped_rows += int(np.count_nonzero((shifted < low) | (shifted > high)))
            width[:] = np.clip(shifted, low, high)
        per_episode.append({
            "episode": episode, "demo_min_state_key": minimum_key, "demo_min_row": minimum_row,
            "old_min_deg": float(np.degrees(old_min)), "old_max_deg": float(np.degrees(old_max)),
            "offset_deg": float(np.degrees(offset)), "clipped_rows": clipped_rows,
            "new_min_deg": float(np.degrees(min(float(states[key][:, width_column].min()) for key in keys))),
            "new_max_deg": float(np.degrees(max(float(states[key][:, width_column].max()) for key in keys))),
        })

    report = {
        "source": str(source.resolve()),
        "method": "independent additive ID 1 offset per episode, matching its minimum to the grasp",
        "motor_id": axis.id,
        "grasp_encoder_ticks": grasp_ticks,
        "grasp_motor_deg": grasp_deg,
        "old_min_range_deg": [min(row["old_min_deg"] for row in per_episode), max(row["old_min_deg"] for row in per_episode)],
        "offset_range_deg": [min(row["offset_deg"] for row in per_episode), max(row["offset_deg"] for row in per_episode)],
        "new_min_deg": min(row["new_min_deg"] for row in per_episode),
        "new_max_deg": max(row["new_max_deg"] for row in per_episode),
        "clipped_rows": sum(row["clipped_rows"] for row in per_episode),
        "episodes": len(per_episode),
        "per_episode": per_episode,
    }
    metadata["width_calibration"] = report
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".width-") as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        np.savez_compressed(stage / "episodes.npz", **arrays)
        (stage / "dataset.json").write_text(json.dumps(metadata, indent=2) + "\n")
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grasp-ticks", type=int, required=True, help="Current ID 1 ticks at the held screw")
    args = parser.parse_args()
    try:
        report = calibrate_width(args.source, args.output, args.grasp_ticks)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
