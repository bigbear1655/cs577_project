"""Export Small Screw observations with each episode's accumulated encoder zero removed."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.gripper_observation import (  # noqa: E402
    MOTOR_IDS, OBSERVATION_REFERENCE, relative_radians,
)
from tools.gripper_control import AXES  # noqa: E402


DATA = ROOT / "reviews/jy/small_screw_diffusion"
STATE_SLICE = slice(7, 11)
# From the movement in the demonstration frames and the four recorded Dynamixel jogs.
TEENSY_CHANNELS_IN_MOTOR_ORDER = (1, 2, 3, 4)
TEENSY_TO_MOTOR_DIRECTION = np.array([1, -1, 1, 1], dtype=np.int64)


def encoder_counts(state, counts_per_rev):
    counts = state[:, STATE_SLICE].astype(np.float64) * (counts_per_rev / (2 * np.pi))
    rounded = np.rint(counts)
    if not np.isfinite(counts).all() or np.max(np.abs(counts - rounded)) >= .1:
        raise ValueError("Expected recorded Teensy counts converted to radians")
    return rounded.astype(np.int64)


def align_episodes(arrays, counts_per_rev):
    by_episode = defaultdict(list)
    for key in arrays:
        if key.endswith("/state"):
            episode, run, _ = key.split("/")
            by_episode[episode].append((int(run), key))
    if not by_episode:
        raise ValueError("Input contains no episodes")

    arrays = dict(arrays)
    reports = []
    low_deg = np.array([AXES[motor_id].low for motor_id in MOTOR_IDS])
    high_deg = np.array([AXES[motor_id].high for motor_id in MOTOR_IDS])
    reorder = np.asarray(TEENSY_CHANNELS_IN_MOTOR_ORDER) - 1
    for episode, runs in sorted(by_episode.items()):
        keys = [key for _, key in sorted(runs)]
        counts = [encoder_counts(arrays[key], counts_per_rev) for key in keys]
        initial_teensy = counts[0][0]
        reference = initial_teensy[reorder] * TEENSY_TO_MOTOR_DIRECTION
        directions = [raw[:, reorder] * TEENSY_TO_MOTOR_DIRECTION for raw in counts]
        displacement = (np.concatenate(directions) - reference) * (360 / counts_per_rev)
        travel_deg = np.ptp(displacement, axis=0)
        start_low = low_deg - displacement.min(axis=0)
        start_high = high_deg - displacement.max(axis=0)
        if np.any(start_low > start_high):
            raise ValueError(f"{episode}: encoder travel exceeds the robot stroke; inspect for a counter reset")

        starts_in_robot_deg = []
        for key, signed_counts in zip(keys, directions, strict=True):
            state = arrays[key].copy()
            aligned = relative_radians(signed_counts, reference, counts_per_rev)
            state[:, STATE_SLICE] = aligned
            arrays[key] = state
            starts_in_robot_deg.append(np.degrees(aligned[0]).tolist())
        reports.append({"episode": episode, "reference_teensy_counts": initial_teensy.tolist(),
                        "reference_teensy_degrees": (initial_teensy * 360 / counts_per_rev).tolist(),
                        "travel_deg_in_motor_order": travel_deg.tolist(), "run_starts_deg": starts_in_robot_deg,
                        "start_interval_deg_from_hard_limits": np.stack([start_low, start_high], axis=-1).tolist(),
                        "rows": sum(len(values) for values in directions)})
    return arrays, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA / "dataset")
    parser.add_argument("--output", type=Path, default=DATA / "dataset_encoder_aligned")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    try:
        meta = json.loads((args.source / "dataset.json").read_text())
        if "gripper_observation" in meta:
            raise ValueError("Source encoder observations have already been converted")
        encoder_map = ROOT / "hardware/handheld_gripper_description/urdf/encoder_map.json"
        counts_per_rev = json.loads(encoder_map.read_text())["counts_per_rev"]
        with np.load(args.source / "episodes.npz", allow_pickle=False) as source:
            arrays, reports = align_episodes(source, counts_per_rev)
        meta["gripper_observation"] = {
            "reference": OBSERVATION_REFERENCE,
            "feature": "gripper_delta_from_episode_start_rad",
            "motor_ids": list(MOTOR_IDS),
            "teensy_channels_in_motor_order": list(TEENSY_CHANNELS_IN_MOTOR_ORDER),
            "teensy_to_motor_direction": TEENSY_TO_MOTOR_DIRECTION.tolist(),
            "counts_per_teensy_revolution": counts_per_rev,
            "joint_units": "radians",
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent, prefix=".aligning-") as temporary:
            stage = Path(temporary) / "data"
            stage.mkdir()
            np.savez_compressed(stage / "episodes.npz", **arrays)
            (stage / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n")
            intervals = np.array([item["start_interval_deg_from_hard_limits"] for item in reports])
            intersection = np.stack([intervals[:, :, 0].max(axis=0), intervals[:, :, 1].min(axis=0)], axis=-1)
            report = {"source": str(args.source.resolve()), "episodes": reports,
                      "rows": sum(item["rows"] for item in reports),
                      "shared_start_interval_deg_from_hard_limits": intersection.tolist()}
            (stage / "alignment.json").write_text(json.dumps(report, indent=2) + "\n")
            stage.rename(args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Aligned {len(reports)} episodes, {report['rows']} rows: {args.output}")


if __name__ == "__main__":
    main()
