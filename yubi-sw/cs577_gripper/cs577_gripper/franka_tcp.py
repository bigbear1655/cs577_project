"""Convert the left Franka's Desk EE pose to the Small Screw policy TCP frame."""

import argparse
import json
import sys
from urllib.request import Request, urlopen

from scipy.spatial.transform import Rotation

from .transforms import pose


# Desk retains the factory -45° yaw. With the confirmed straight flange attachment,
# policy +X points along the fingers, +Z points toward the GoPro side of the tool.
# Both frames use the same hand-tip origin configured in Desk.
FLANGE_FROM_DESK_AXES = Rotation.from_euler("z", -45, degrees=True)
FLANGE_FROM_POLICY_AXES = Rotation.from_matrix([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
DESK_FROM_POLICY_AXES = FLANGE_FROM_DESK_AXES.inv() * FLANGE_FROM_POLICY_AXES


def desk_to_policy_tcp(desk_pose):
    """Convert [x, y, z, qx, qy, qz, qw] from the Desk to policy TCP convention."""
    xyz, base_from_desk_axes = pose(desk_pose)
    base_from_policy_axes = base_from_desk_axes * DESK_FROM_POLICY_AXES
    return [*xyz, *base_from_policy_axes.as_quat().tolist()]


def policy_tcp_to_desk(policy_pose):
    """Express a goal TCP pose in the Desk convention, keeping its base-frame origin."""
    xyz, base_from_policy_axes = pose(policy_pose)
    base_from_desk_axes = base_from_policy_axes * DESK_FROM_POLICY_AXES.inv()
    return [*xyz, *base_from_desk_axes.as_quat().tolist()]


def left_tcp_poses(state):
    left = state.get("left") if isinstance(state, dict) else None
    if not isinstance(left, dict) or left.get("frame_id") != "O_T_EE" or left.get("dummy"):
        raise ValueError("Expected a physical left arm reporting O_T_EE")
    desk_pose = left.get("tcp_pose")
    policy_pose = desk_to_policy_tcp(desk_pose)
    basis = Rotation.from_quat(policy_pose[3:]).as_matrix()
    return {
        "arm": "left",
        "reference_frame": "robot_base",
        "pose_order": ["x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"],
        "desk_tcp_pose": desk_pose,
        "policy_tcp_pose": policy_pose,
        "policy_axes_in_robot_base": {axis: basis[:, i].tolist() for i, axis in enumerate(("+X", "+Y", "+Z"))},
    }


def read_state(robot_url, timeout=5):
    request = Request(f"{robot_url.rstrip('/')}/get_state", method="POST")
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", help="HTTP server base URL; omit to read get_state JSON from stdin")
    args = parser.parse_args()
    try:
        state = read_state(args.robot) if args.robot else json.load(sys.stdin)
        result = left_tcp_poses(state)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
