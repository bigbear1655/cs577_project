"""Prepare the Small Screw tag-policy pilot from existing bags.

source /opt/ros/humble/setup.bash
python3 tools/prepare_small_screw_policy.py

Writes only a compact NPZ and report under reviews/. The pilot uses the delay
pair measured in the first Small Screw review; verify it across held-out bags
before treating the dataset as calibrated for deployment.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

import cv2
from geometry_msgs.msg import PoseStamped
from mcap.reader import make_reader
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.apriltag_pose import SQUARE, make_detector, solve_square  # noqa: E402
from cs577_gripper.export_lerobot import (  # noqa: E402
    BODY_TOPIC, Capture, IMAGE_TOPIC, PACKET_TOPICS, Sample,
    motor_sample, pico_sample, stamp_ns, synchronize,
)
from cs577_gripper.policy_dataset import tcp_poses  # noqa: E402
from cs577_gripper.relative import rotation_to_vector  # noqa: E402
from cs577_gripper.transforms import fixed_chain, pose  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

TAG_IDS = (5, 4)  # board, small screw
FEATURES_PER_TAG = 11  # translation in tag-edge units, rot6d, visible now, age in seconds
MAX_TAG_AGE = .25
OFFSETS_MS = {"gopro_minus_pico": 760.0, "gopro_minus_teensy": 735.0}


def tag_poses(jpeg, detect, matrix, distortion):
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    corners, ids, _ = detect(frame)
    poses = np.full((len(TAG_IDS), 9), np.nan)
    if ids is None:
        return poses
    for tag, points in zip(ids.ravel(), corners):
        if tag not in TAG_IDS:
            continue
        solved = solve_square(points, matrix, distortion)
        if solved is None:
            continue
        rotation, translation, _ = solved
        axes = rotation_to_vector(Rotation.from_rotvec(rotation), "rot6d")
        poses[TAG_IDS.index(tag)] = np.r_[translation, axes]
    return poses


def causal_tag_history(timeline):
    history = np.zeros((len(timeline.times), len(TAG_IDS), FEATURES_PER_TAG))
    last_time = np.full(len(TAG_IDS), -np.inf)
    last = np.zeros((len(TAG_IDS), 9))
    for i, (time, values) in enumerate(zip(timeline.times, timeline.values)):
        if i and timeline.runs[i] != timeline.runs[i - 1]:
            last_time.fill(-np.inf)
        present = np.isfinite(values).all(axis=1)
        last_time[present] = time
        last[present] = values[present]
        age = time - last_time
        valid = age <= MAX_TAG_AGE
        history[i, valid, :9] = last[valid]
        history[i, :, 9] = present
        history[i, :, 10] = np.minimum(age, MAX_TAG_AGE)
    return history.reshape(len(history), -1)


def convert_bag(path, detector_backend="opencv"):
    cv2.setNumThreads(1)
    detect = make_detector(detector_backend)
    camera_file = ROOT / "config/gopro_intrinsics.yaml"
    model = yaml.safe_load(camera_file.read_text())["models"]["fisheye"]
    matrix = np.array(model["camera_matrix"]["data"]).reshape(3, 3)
    distortion = np.array(model["distortion_coefficients"]["data"])
    urdf = ROOT / "hardware/handheld_gripper_description/urdf/handheld_gripper.urdf"
    tcp = fixed_chain(ElementTree.parse(urdf).getroot(), "handheld_root", "tcp")
    packets = {name: [] for name in PACKET_TOPICS.values()}
    images, bodies = {}, {}
    for source in sorted(path.glob("*.mcap")):
        with source.open("rb") as f:
            for _, channel, item in make_reader(f, validate_crcs=True).iter_messages(
                    topics=[*PACKET_TOPICS, IMAGE_TOPIC, BODY_TOPIC]):
                topic = channel.topic
                if topic == IMAGE_TOPIC:
                    msg = deserialize_message(item.data, CompressedImage)
                    images[stamp_ns(msg)] = tag_poses(msg.data, detect, matrix, distortion)
                elif topic == BODY_TOPIC:
                    msg = deserialize_message(item.data, PoseStamped)
                    if msg.header.frame_id != "pico_origin":
                        raise ValueError(f"unexpected body frame {msg.header.frame_id}")
                    p, q = msg.pose.position, msg.pose.orientation
                    bodies[stamp_ns(msg)] = pose([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
                else:
                    packets[PACKET_TOPICS[topic]].append(json.loads(deserialize_message(item.data, String).data))
    if len(images) != len(packets["camera"]) or not images:
        raise ValueError(f"{path}: invalid image/timing counts")
    streams = (
        [Sample(p["pts_ns"], p["receive_ros_ns"], p["stream_id"], images[p["image_stamp_ns"]])
         for p in packets["camera"]],
        [pico_sample(p, bodies, "pico_origin") for p in packets["pico"]],
        [motor_sample(p) for p in packets["motor"]],
    )
    timelines, slices, _ = synchronize(
        streams, Capture(path, OFFSETS_MS["gopro_minus_pico"], OFFSETS_MS["gopro_minus_teensy"], "Small Screw"))
    camera, pico, motor = timelines
    scene = causal_tag_history(camera)
    runs = []
    for _, indices in slices:
        camera_i, pico_i, motor_i = indices
        roots = np.array([pico.values[i][1] for i in pico_i])
        ee = tcp_poses(roots, tcp)
        jaws = np.array([motor.values[i] for i in motor_i])
        runs.append((scene[camera_i], np.c_[ee, jaws]))
    visible = np.isfinite(np.stack(list(images.values()))).all(axis=-1)
    return path.parent.name, runs, visible.sum(axis=0).tolist(), len(visible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT / "reviews/jy/small_screw_policy_pilot")
    parser.add_argument("--detector", choices=("opencv", "apriltag3"), default="opencv",
                        help="apriltag3 uses the official AprilRobotics Python binding at full resolution")
    args = parser.parse_args()
    episodes = sorted((ROOT / "data/small_screw_JY").glob("*/bag"))
    if not episodes:
        raise ValueError("No Small Screw bags found")
    args.output.mkdir(parents=True, exist_ok=True)
    base = {}
    reports = []
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        convert = partial(convert_bag, detector_backend=args.detector)
        for episode, runs, visible, frames in executor.map(convert, episodes):
            for i, (tags, state) in enumerate(runs):
                base[f"{episode}/{i}/tags"] = tags.astype(np.float32)
                base[f"{episode}/{i}/state"] = state.astype(np.float32)
            row = {"episode": episode, "camera_frames": frames, "visible_frames": dict(zip(TAG_IDS, visible)),
                   "synchronized_rows": sum(len(state) for _, state in runs)}
            print(json.dumps(row), flush=True)
            reports.append(row)
    target = args.output / "episodes.npz"
    np.savez_compressed(target, **base)
    report = {"fps": 30, "tag_ids": TAG_IDS, "translation": "per-tag edge units", "tag_pose_frame": "camera",
              "tcp_pose_frame": "pico_origin", "offsets_ms": OFFSETS_MS, "offset_scope": "pilot; first bag measured",
              "max_tag_age_s": MAX_TAG_AGE, "tag_detector": args.detector, "episodes": reports}
    (args.output / "dataset.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
