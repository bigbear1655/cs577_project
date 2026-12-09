"""Put the cached Small Screw tag poses in the handheld TCP without rereading bags."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.tag_features import tags_in_tcp  # noqa: E402
from cs577_gripper.transforms import tcp_from_camera  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "reviews/jy/small_screw_policy_pilot")
    parser.add_argument("--output", type=Path, default=ROOT / "reviews/jy/small_screw_policy_tcp_pilot")
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Choose a different output directory for the converted dataset")

    source_meta = json.loads((args.source / "dataset.json").read_text())
    if source_meta["tag_pose_frame"] != "camera" or source_meta["translation"] != "per-tag edge units":
        raise ValueError("Expected camera-frame input in per-tag edge units")
    sizes = yaml.safe_load((ROOT / "config/apriltag_sizes.yaml").read_text())["black_edge_mm"]
    tag_mm = [sizes[tag] for tag in source_meta["tag_ids"]]
    urdf = ROOT / "hardware/handheld_gripper_description/urdf/handheld_gripper.urdf"
    handheld_mount = tcp_from_camera(urdf, "handheld_root")
    with np.load(args.source / "episodes.npz") as data:
        arrays = {
            key: tags_in_tcp(data[key], np.array(tag_mm) / 1000, handheld_mount)
            if key.endswith("/tags") else data[key]
            for key in data.files
        }

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "episodes.npz", **arrays)
    meta = {**source_meta, "tag_pose_frame": "tcp", "translation": "metres", "tag_edge_mm": tag_mm,
            "tag_mount_source": "Nominal handheld URDF; deployment uses the robot camera-to-TCP transform."}
    (args.output / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Converted tag poses from {len(source_meta['episodes'])} episodes to the handheld TCP")


if __name__ == "__main__":
    main()
