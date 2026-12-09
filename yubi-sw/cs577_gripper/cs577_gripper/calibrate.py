"""Register PICO tracking space to the table with the gripper in a known pose."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import rclpy
import yaml
from scipy.spatial.transform import Rotation
from std_msgs.msg import String

from .bridge import controller_transform
from .transforms import compose, inverse, pose


def calibrate(samples, table_from_home, controller_from_gripper):
    positions = np.array([sample[0] for sample in samples])
    rotations = Rotation.concatenate([sample[1] for sample in samples])
    centre, orientation = positions.mean(axis=0), rotations.mean()
    if (np.linalg.norm(positions - centre, axis=1).max() > 0.005
            or (rotations * orientation.inv()).magnitude().max() > np.deg2rad(2)):
        raise ValueError("controller moved during calibration; keep the gripper seated and retry")
    origin_from_home = compose((centre, orientation), pose(controller_from_gripper))
    xyz, rotation = compose(pose(table_from_home), inverse(origin_from_home))
    return [*xyz.tolist(), *rotation.as_quat().tolist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--table-from-home", nargs=7, type=float, required=True)
    parser.add_argument("--controller-from-gripper", nargs=7, type=float, required=True)
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("calibrate_dock", namespace="/cs577")
    samples = []
    origin = None
    previous_seq = None

    def receive(msg):
        nonlocal origin, previous_seq
        packet = json.loads(msg.data)
        identity = (packet["origin_id"], packet["side"])
        if not packet["tracked"] or origin != identity:
            samples.clear()
            previous_seq = None
            origin = identity
        if packet["tracked"] and (previous_seq is None or packet["seq"] > previous_seq):
            samples.append(controller_transform(packet))
            previous_seq = packet["seq"]

    node.create_subscription(String, "pico/sample", receive, 100)
    try:
        deadline = monotonic() + 10.0
        while len(samples) < 30 and monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if len(samples) < 30:
            raise ValueError("timed out waiting for 30 tracked controller samples")
        transform = calibrate(samples, args.table_from_home, args.controller_from_gripper)
        result = dict(origin_id=origin[0], side=origin[1], table_from_origin=transform,
                      controller_from_gripper=args.controller_from_gripper)
        with args.output.open("x") as out:
            yaml.safe_dump(result, out)
        print(args.output.resolve())
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Calibration failed: {exc}\n")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
