"""Generate an animation for the Panda URDF viewer, without connecting to a robot."""

import argparse
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.franka_tcp import FLANGE_FROM_DESK_AXES  # noqa: E402
from cs577_gripper.transforms import fixed_chain  # noqa: E402
from tools.replay_small_screw_arm import Workspace, audit_dataset, relative_to, retime, split_pose  # noqa: E402
from tools.replay_small_screw_finger import AXES, DEFAULT_DATASET, load_trajectory  # noqa: E402

PANDA_MODEL = (ROOT.parent.parent / "universal_manipulation_interface/diffusion_policy/env/kitchen/"
               "relay_policy_learning/third_party/franka/assets/chain0.xml")
GRIPPER_URDF = Path.home() / "Downloads/robot_gripper_franka_description/urdf/robot_gripper_franka.urdf"
START_COMPARISON = ROOT / "reviews/jy/small_screw_policy_pilot/start_alignment_calibrated_20261206/comparison.json"
JOINT_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -.0175, -2.8973])
JOINT_MAX = np.array([2.8973, 1.7628, 2.8973, -.0698, 2.8973, 3.7525, 2.8973])
JOINT_SEED = np.array([.02, .28, .06, -2.13, -.02, 2.33, .91])


def panda_kinematics(chain_file, gripper):
    root = ElementTree.parse(chain_file).getroot()
    bodies = [root.find(f".//body[@name='panda0_link{i}']") for i in range(1, 8)]
    origins = [np.fromstring(body.get("pos"), sep=" ") for body in bodies]
    # Match the joint frames used by sim/mount.js, including its two Panda URDF corrections.
    fixed = [Rotation.from_quat(np.roll(np.fromstring(body.get("quat", "1 0 0 0"), sep=" "), -1)).as_matrix()
             for body in bodies]
    fixed[5:] = [Rotation.from_euler("x", np.pi / 2).as_matrix()] * 2
    flange = bodies[-1].find("geom[@mesh='hand_viz']")
    flange_origin = np.fromstring(flange.get("pos"), sep=" ")
    flange_to_tcp, _ = fixed_chain(gripper, "franka_flange", "tcp")
    link7_tcp = flange_origin + flange_to_tcp
    desk_axes = FLANGE_FROM_DESK_AXES.as_matrix()

    def forward(q):
        position = np.zeros(3)
        axes = np.eye(3)
        for origin, pre, z_rotation in zip(origins, fixed, Rotation.from_euler("z", q).as_matrix(), strict=True):
            position += axes @ origin
            axes = axes @ pre @ z_rotation
        return position + axes @ link7_tcp, Rotation.from_matrix(axes @ desk_axes)

    return forward


def inverse_trajectory(targets, forward):
    joints, position_errors, rotation_errors = [], [], []
    previous = JOINT_SEED
    for i, (xyz, rotation) in enumerate(zip(*split_pose(targets), strict=True)):
        def residual(q):
            actual_xyz, actual_rotation = forward(q)
            return np.r_[actual_xyz - xyz, .2 * (rotation.inv() * actual_rotation).as_rotvec(),
                         .0002 * (q - previous)]

        result = least_squares(residual, previous, bounds=(JOINT_MIN, JOINT_MAX), max_nfev=100)
        previous = result.x
        actual_xyz, actual_rotation = forward(previous)
        position_error = np.linalg.norm(actual_xyz - xyz) * 1000
        rotation_error = np.degrees((rotation.inv() * actual_rotation).magnitude())
        if position_error > .5 or rotation_error > .25:
            raise ValueError(f"Frame {i}: no Panda IK within 0.5 mm and 0.25°")
        joints.append(previous)
        position_errors.append(position_error)
        rotation_errors.append(rotation_error)
    return np.asarray(joints), max(position_errors), max(rotation_errors)


def rack_trajectory(gripper, fingers):
    motor = np.column_stack([[axis.angle(tick) for tick in channel]
                             for axis, channel in zip(AXES.values(), fingers.T, strict=True)])
    motor_map = json.loads((ROOT / "hardware/robot_gripper_description/urdf/motor_map.json").read_text())
    radius = motor_map["pinion_pitch_radius_m"]
    rack_angles = {"grasp": AXES[1].low - motor[:, 0], "vertical": AXES[2].center - motor[:, 1]}
    joints = {}
    for name in ("grasp", "vertical", "L_tip", "R_tip"):
        limit = gripper.find(f"joint[@name='{name}']/limit")
        low, high = float(limit.get("lower")), float(limit.get("upper"))
        if name in rack_angles:
            zero = high if name == "grasp" else 0.0
            joints[name] = (zero + radius * np.deg2rad(rack_angles[name])).clip(low, high)
        else:
            joints[name] = np.full(len(motor), low)
    return motor, np.column_stack(list(joints.values())), list(joints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda-chain", type=Path, default=PANDA_MODEL)
    parser.add_argument("--gripper-urdf", type=Path, default=GRIPPER_URDF)
    parser.add_argument("--output", type=Path, default=ROOT / "hardware/sim/generated/small_screw_arm_30.json")
    args = parser.parse_args()
    episode, moving, fps = load_trajectory(DEFAULT_DATASET, "30", tuple(AXES.values())[:2], close_offset_deg=2)
    demo, _, _ = audit_dataset(DEFAULT_DATASET, episode)
    xyz, rotvec = relative_to(demo[0], demo)
    fingers = np.column_stack((moving, np.full(len(moving), AXES[3].maximum),
                               np.full(len(moving), AXES[4].minimum)))
    hz = 10
    xyz, rotvec, fingers = retime(xyz, rotvec, fingers, hz)
    start = json.loads(START_COMPARISON.read_text())["actual_desk_tcp"]
    start[2] += .03
    workspace = Workspace(start, xyz, rotvec, None)
    gripper = ElementTree.parse(args.gripper_urdf).getroot()
    arm, mm, degrees = inverse_trajectory(workspace.targets, panda_kinematics(args.panda_chain, gripper))
    motor, rack, names = rack_trajectory(gripper, fingers)
    payload = {
        "episode": episode, "source_hz": fps, "hz": hz, "start_tcp": start,
        "workspace": workspace.bounds(), "max_ik_pos_error_mm": mm, "max_ik_rot_error_deg": degrees,
        "rack_names": names, "arm_joints_rad": arm.round(8).tolist(), "rack_m": rack.round(7).tolist(),
        "motor_deg": motor.round(2).tolist(), "tcp_xyz_m": workspace.targets[:, :3].round(7).tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"{len(arm)} frames, maximum IK error {mm:.4f} mm / {degrees:.4f}°: {args.output}")


if __name__ == "__main__":
    main()
