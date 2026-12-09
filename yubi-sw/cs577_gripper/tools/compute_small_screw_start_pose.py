"""Optionally reproduce a single demo start for inspection. Sends no commands.

Reproducing a start pose is not a calibration and is not required by the policy.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.relative import vector_to_rotation  # noqa: E402
from cs577_gripper.transforms import compose, inverse, pose, tcp_from_camera  # noqa: E402


def camera_from_tag(record, scale_m):
    translation = np.asarray(record["t_edge_units"], dtype=float) * scale_m
    rotation = vector_to_rotation(record["rot6d"], "rot6d")[0]
    return translation, rotation


def report_pose(transform):
    translation, rotation = transform
    return {"translation_m": np.asarray(translation).round(6).tolist(),
            "rotation_xyzw": rotation.as_quat().round(7).tolist(),
            "rotation_vector_deg": np.degrees(rotation.as_rotvec()).round(4).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path, help="Start alignment comparison.json")
    parser.add_argument("--tag-size-mm", type=float, help="Override the configured black square side of tag 5")
    parser.add_argument("--base-from-tcp", type=float, nargs=7,
                        metavar=("X", "Y", "Z", "QX", "QY", "QZ", "QW"),
                        help="Robot pose at capture; position in metres and rotation as xyzw quaternion")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    tag_config = ROOT / "config/apriltag_sizes.yaml"
    sizes_mm = yaml.safe_load(tag_config.read_text())["black_edge_mm"]
    if args.tag_size_mm is None:
        args.tag_size_mm = float(sizes_mm[5])
    if not np.isfinite(args.tag_size_mm) or args.tag_size_mm <= 0:
        parser.error("The tag side must be positive and finite")
    if args.base_from_tcp and (not np.isfinite(args.base_from_tcp).all()
                              or not np.isclose(np.linalg.norm(args.base_from_tcp[3:]), 1, atol=.002)):
        parser.error("Provide a finite robot pose with a unit quaternion")

    data = json.loads(args.comparison.read_text())
    scale = args.tag_size_mm / 1000
    recorded = camera_from_tag(data["reference"]["5"], scale)
    live = camera_from_tag(data["live"]["5"], scale)

    urdf = ROOT / "hardware"
    demo_mount = tcp_from_camera(
        urdf / "handheld_gripper_description/urdf/handheld_gripper.urdf", "handheld_root")
    robot_mount = tcp_from_camera(
        urdf / "robot_gripper_description/urdf/robot_gripper.urdf", "robot_gripper_root")
    board_from_demo_tcp = compose(inverse(recorded), inverse(demo_mount))
    now_from_board = compose(robot_mount, live)
    now_from_target = compose(now_from_board, board_from_demo_tcp)

    result = {"tag_id": 5, "tag_size_mm": args.tag_size_mm, "reference_episode": data["reference_episode"],
              "reference_frame": data["reference_frame"],
              "live_snapshot": data.get("live_snapshot_dir", data["live_source"]),
              "mount_source": "Nominal URDF mounts for demonstration and robot",
              "current_camera_from_reference_camera": report_pose(compose(live, inverse(recorded))),
              "board_from_demo_tcp": report_pose(board_from_demo_tcp),
              "current_robot_tcp_from_target_robot_tcp": report_pose(now_from_target)}
    for key, board in (("reference", recorded), ("live", live)):
        screw = data[key].get("4", {})
        if screw.get("t_edge_units") is not None:
            result[f"{key}_board_from_screw_tag"] = report_pose(
                compose(inverse(board), camera_from_tag(screw, float(sizes_mm[4]) / 1000)))
    if args.base_from_tcp:
        result["robot_base_from_target_robot_tcp"] = report_pose(compose(pose(args.base_from_tcp), now_from_target))
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
