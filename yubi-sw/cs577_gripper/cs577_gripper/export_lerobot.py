"""Export synchronized CS577 ROS bags to a YUBI-style LeRobot v3 dataset."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from geometry_msgs.msg import PoseStamped
import numpy as np
from PIL import Image
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from .bridge import controller_transform
from .transforms import IDENTITY, compose, numbers, pose


FPS = 30
NS_PER_SECOND = 1_000_000_000
COUNTS_PER_REV = 14_400
ENCODERS = ("enc1", "enc2", "enc3", "enc4")
IMAGE = "observation.image.right"
# LeRobot's statistics validator assumes any feature containing "image" is a pixel array.
CAMERA_FRESH = "observation.camera.right.is_fresh"
JOINTS = "observation.joint_states"
JOINT_ACTION = "action.joint_states"
POSES = ("right_controller", "right_hand_root")
IMAGE_TOPIC = "/cs577/camera/image_raw/compressed"
BODY_TOPIC = "/cs577/gripper/body_pose"
PACKET_TOPICS = {
    "/cs577/camera/frame_timing": "camera",
    "/cs577/pico/sample": "pico",
    "/cs577/motor/sample": "motor",
}


@dataclass
class Sample:
    source_ns: int
    receive_ns: int
    clock_id: str
    value: object


@dataclass
class Timeline:
    times: np.ndarray
    runs: np.ndarray
    max_ages: np.ndarray
    values: list


@dataclass
class Capture:
    bag: Path
    gopro_minus_pico_ms: float
    gopro_minus_teensy_ms: float
    task: str


def stamp_ns(msg):
    return msg.header.stamp.sec * NS_PER_SECOND + msg.header.stamp.nanosec


def bag_messages(bag, topics):
    files = sorted(bag.glob("*.mcap"))
    if files:
        try:
            from mcap.reader import make_reader
        except ImportError:
            pass  # ROS storage plugin also supports MCAP when installed.
        else:
            for path in files:
                with path.open("rb") as handle:
                    for _, channel, msg in make_reader(handle, validate_crcs=True).iter_messages(topics=topics):
                        yield channel.topic, msg.data
            return

    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(bag), storage_id="mcap"), ConverterOptions("cdr", "cdr"))
    reader.set_filter(StorageFilter(topics=topics))
    while reader.has_next():
        topic, raw, _ = reader.read_next()
        yield topic, raw


def read_bag(bag, image_dir, pose_frame):
    packets = {key: [] for key in PACKET_TOPICS.values()}
    body_poses = {}
    images = {}
    for topic, raw in bag_messages(bag, [IMAGE_TOPIC, BODY_TOPIC, *PACKET_TOPICS]):
        if topic == IMAGE_TOPIC:
            msg = deserialize_message(raw, CompressedImage)
            stamp = stamp_ns(msg)
            if not msg.data or stamp in images:
                raise ValueError(f"invalid or duplicate JPEG at {stamp}")
            path = image_dir / f"{stamp}.jpg"
            path.write_bytes(msg.data.tobytes())
            images[stamp] = path
        elif topic == BODY_TOPIC:
            msg = deserialize_message(raw, PoseStamped)
            p, q = msg.pose.position, msg.pose.orientation
            if msg.header.frame_id != "pico_origin":
                raise ValueError(f"unexpected gripper body frame {msg.header.frame_id!r}")
            body_poses[stamp_ns(msg)] = pose([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
        else:
            packets[PACKET_TOPICS[topic]].append(json.loads(deserialize_message(raw, String).data))

    for name, rows in packets.items():
        if not rows:
            raise ValueError(f"no {name} samples found")
    camera = packets["camera"]
    image_stamps = {packet["image_stamp_ns"] for packet in camera}
    if len(image_stamps) != len(camera) or image_stamps != images.keys():
        raise ValueError("JPEGs and frame timing messages must match by image stamp")
    if any(packet["pts_ns"] is None for packet in camera):
        raise ValueError("Camera frame timing is missing PTS")
    shapes = {(packet["height"], packet["width"], 3) for packet in camera}
    if len(shapes) != 1:
        raise ValueError("Camera frame dimensions change within the bag")

    return (
        [Sample(p["pts_ns"], p["receive_ros_ns"], p["stream_id"], images[p["image_stamp_ns"]])
         for p in camera],
        [pico_sample(p, body_poses, pose_frame) for p in packets["pico"]],
        [motor_sample(p) for p in packets["motor"]],
    ), shapes.pop()


def pico_sample(packet, body_poses, pose_frame):
    if packet["side"] != "right":
        raise ValueError("the CS577 dataset uses the right PICO controller")
    received = packet["receive_ros_ns"]
    body = body_poses.get(received)
    value = None
    if packet["tracked"] and body is not None:
        controller = controller_transform(packet)
        if pose_frame == "table":
            calibration = packet.get("calibration", {})
            if (calibration.get("origin_id") != packet["origin_id"]
                    or calibration.get("side") != packet["side"]):
                raise ValueError("table frame requires a recorded calibration for the PICO origin")
            table_from_origin = pose(calibration["table_from_origin"])
            controller = compose(table_from_origin, controller)
            body = compose(table_from_origin, body)
        value = tuple(np.r_[xyz, rotation.as_quat()] for xyz, rotation in (controller, body))
    return Sample(packet["source_ns"], received, packet["origin_id"], value)


def motor_sample(packet):
    counts = dict(zip(packet["names"], numbers(packet["values"], len(ENCODERS))))
    units = dict(zip(packet["names"], packet["units"]))
    if counts.keys() != set(ENCODERS) or any(units.get(name) != "count" for name in ENCODERS):
        raise ValueError("expected four Teensy encoder channels in counts")
    angles = np.array([counts[name] for name in ENCODERS]) * (math.tau / COUNTS_PER_REV)
    return Sample(packet["source_ns"], packet["receive_ros_ns"], packet["clock_segment"], angles)


def fit_clock(samples, origin_ns):
    source = np.array([(p.source_ns - samples[0].source_ns) / NS_PER_SECOND for p in samples])
    arrival = np.array([(p.receive_ns - origin_ns) / NS_PER_SECOND for p in samples])
    if len(samples) < 2:
        return arrival
    use = np.ones(len(samples), dtype=bool)
    for _ in range(4):
        slope, offset = np.polyfit(source[use], arrival[use], 1)
        fitted = source * slope + offset
        residual = arrival - fitted
        error = np.abs(residual - np.median(residual))
        use = error <= max(0.003, 3 * 1.4826 * np.median(error))
        if np.count_nonzero(use) < 2:
            break
    if not math.isfinite(slope) or slope <= 0:
        raise ValueError("device timestamps cannot be mapped to a monotonic host clock")
    return fitted


def make_timeline(samples, origin_ns, correction_s):
    clocks = {}
    for sample in samples:
        clocks.setdefault(sample.clock_id, {})[sample.source_ns] = sample
    times, runs, max_ages, values = [], [], [], []
    next_run = 0
    for clock in clocks.values():
        ordered = [clock[key] for key in sorted(clock)]
        corrected = fit_clock(ordered, origin_ns) + correction_s
        gaps = np.diff(corrected)
        period = np.median(gaps) if len(gaps) else 0.0
        max_age = max(2 / FPS, 3 * period)
        available = np.array([sample.value is not None for sample in ordered])
        boundaries = (gaps > max_age) | (available[1:] != available[:-1])
        local_runs = next_run + np.r_[0, np.cumsum(boundaries)]
        next_run = local_runs[-1] + 1
        times.extend(corrected)
        runs.extend(local_runs)
        max_ages.extend([max_age] * len(ordered))
        values.extend(p.value for p in ordered)
    order = np.argsort(times, kind="stable")
    return Timeline(np.array(times)[order], np.array(runs)[order], np.array(max_ages)[order],
                    [values[i] for i in order])


def synchronize(streams, capture, fps=FPS):
    origin_ns = min(p.receive_ns for stream in streams for p in stream)
    gopro_shift = -capture.gopro_minus_teensy_ms / 1000
    pico_shift = (capture.gopro_minus_pico_ms - capture.gopro_minus_teensy_ms) / 1000
    timelines = [make_timeline(stream, origin_ns, shift)
                 for stream, shift in zip(streams, (gopro_shift, pico_shift, 0.0))]
    start = max(t.times[0] for t in timelines)
    stop = min(t.times[-1] for t in timelines)
    if stop < start:
        raise ValueError("capture has no common time range after latency correction")
    grid = start + np.arange(math.floor((stop - start) * fps) + 1) / fps
    selected = np.stack([np.searchsorted(t.times, grid, side="right") - 1 for t in timelines])
    usable = np.ones(len(grid), dtype=bool)
    chosen_runs = []
    for timeline, indexes in zip(timelines, selected):
        usable &= grid - timeline.times[indexes] <= timeline.max_ages[indexes]
        usable &= np.fromiter((timeline.values[i] is not None for i in indexes), bool, len(grid))
        chosen_runs.append(timeline.runs[indexes])
    rows = np.flatnonzero(usable)
    if len(rows) == 0:
        raise ValueError("capture has no rows with valid tracking, encoder and camera data")
    boundaries = (np.diff(rows) != 1) | np.any(np.diff(np.array(chosen_runs)[:, rows], axis=1) != 0, axis=0)
    runs = np.split(rows, np.flatnonzero(boundaries) + 1)
    return timelines, [(grid[run[0]], selected[:, run]) for run in runs], origin_ns


def vector_feature(names, dtype="float64"):
    return {"dtype": dtype, "shape": (len(names),), "names": list(names)}


def dataset_features(image_shape):
    fresh = vector_feature(["is_fresh"], "bool")
    features = {
        IMAGE: {"dtype": "video", "shape": image_shape, "names": ["height", "width", "channels"]},
        CAMERA_FRESH: fresh,
        JOINTS: vector_feature([f"{name}_pinion_rad" for name in ENCODERS]),
        f"{JOINTS}.is_fresh": fresh,
        JOINT_ACTION: vector_feature([f"{name}_pinion_rad" for name in ENCODERS]),
        f"{JOINT_ACTION}.is_fresh": fresh,
        "observation.pose.right_controller.tracked": vector_feature(["tracked"], "bool"),
    }
    absolute = vector_feature(["x", "y", "z", "qx", "qy", "qz", "qw"])
    relative = vector_feature(["dx", "dy", "dz", "dqx", "dqy", "dqz", "dqw"])
    for name in POSES:
        features[f"observation.pose.{name}.absolute"] = absolute
        features[f"observation.pose.{name}.absolute.is_fresh"] = fresh
        features[f"observation.pose.{name}.relative"] = relative
        features[f"action.pose.{name}.relative"] = relative
        features[f"action.pose.{name}.relative.is_fresh"] = fresh
    return features


def pose_rows(selected):
    absolute = np.array(selected)
    quaternion = absolute[:, 3:]
    flip = np.einsum("ij,ij->i", quaternion[:-1], quaternion[1:]) < 0
    quaternion[1:] *= np.cumprod(np.where(flip, -1, 1))[:, None]
    relative = np.tile(IDENTITY, (len(absolute), 1))
    if len(absolute) > 1:
        previous_from_world = Rotation.from_quat(quaternion[:-1]).inv()
        relative[1:, :3] = previous_from_world.apply(np.diff(absolute[:, :3], axis=0))
        delta_quaternion = (previous_from_world * Rotation.from_quat(quaternion[1:])).as_quat()
        delta_quaternion[delta_quaternion[:, -1] < 0] *= -1
        relative[1:, 3:] = delta_quaternion
    return absolute, relative


def write_episode(dataset, timelines, indexes, shape, task):
    camera, pico, motor = timelines
    camera_indexes, pico_indexes, motor_indexes = indexes
    paired_poses = np.array([pico.values[i] for i in pico_indexes])
    trajectories = [pose_rows(paired_poses[:, slot]) for slot in range(len(POSES))]
    joints = np.array([motor.values[i] for i in motor_indexes])
    fresh = np.c_[np.ones(3, dtype=bool), np.diff(indexes, axis=1) != 0]
    for row, camera_index in enumerate(camera_indexes):
        if fresh[0, row]:
            with Image.open(camera.values[camera_index]) as jpeg:
                rgb = np.array(jpeg.convert("RGB"))
            if rgb.shape != shape:
                raise ValueError(f"JPEG shape {rgb.shape} does not match frame timing {shape}")
        frame = {
            "task": task,
            IMAGE: rgb,
            CAMERA_FRESH: fresh[0, row:row+1],
            JOINTS: joints[row],
            f"{JOINTS}.is_fresh": fresh[2, row:row+1],
            JOINT_ACTION: joints[min(row + 1, len(joints) - 1)],
            f"{JOINT_ACTION}.is_fresh": fresh[2, row:row+1],
            "observation.pose.right_controller.tracked": np.array([True]),
        }
        for name, (absolute, relative) in zip(POSES, trajectories):
            frame[f"observation.pose.{name}.absolute"] = absolute[row]
            frame[f"observation.pose.{name}.absolute.is_fresh"] = fresh[1, row:row+1]
            frame[f"observation.pose.{name}.relative"] = relative[row]
            frame[f"action.pose.{name}.relative"] = relative[row]
            frame[f"action.pose.{name}.relative.is_fresh"] = fresh[1, row:row+1]
        dataset.add_frame(frame)
    dataset.save_episode()


def export_dataset(captures, output, repo_id, pose_frame):
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as error:
        raise RuntimeError(f"install the LeRobot export dependencies from the README ({error})") from error

    if output.exists():
        raise ValueError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset, image_shape = None, None
    provenance = {"repo_id": repo_id, "fps": FPS, "pose_frame": pose_frame,
                  "joint_units": "pinion radians from the recorded encoder zero", "episodes": []}
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as work:
        stage = Path(work) / "dataset"
        try:
            for capture in captures:
                with TemporaryDirectory(dir=work, prefix="jpeg-") as images:
                    try:
                        streams, shape = read_bag(capture.bag, Path(images), pose_frame)
                        timelines, runs, origin_ns = synchronize(streams, capture)
                        if dataset is None:
                            image_shape = shape
                            dataset = LeRobotDataset.create(
                                repo_id=repo_id, root=stage, fps=FPS, robot_type="cs577_gripper",
                                features=dataset_features(shape), vcodec="h264", encoder_threads=4,
                                image_writer_threads=4, video_backend="pyav",
                            )
                        if shape != image_shape:
                            raise ValueError(f"camera shape {shape} differs from the dataset shape {image_shape}")
                        for start, indexes in runs:
                            write_episode(dataset, timelines, indexes, shape, capture.task)
                            episode = len(provenance["episodes"])
                            provenance["episodes"].append({
                                "episode_index": episode,
                                "source_capture": capture.bag.parent.name,
                                "task": capture.task,
                                "gopro_minus_pico_ms": capture.gopro_minus_pico_ms,
                                "gopro_minus_teensy_ms": capture.gopro_minus_teensy_ms,
                                "reference_start_ros_ns": origin_ns + round(start * NS_PER_SECOND),
                                "length": indexes.shape[1],
                            })
                            print(f"{capture.bag.parent.name}: episode {episode}, {indexes.shape[1]} frames",
                                  flush=True)
                    except (KeyError, OSError, RuntimeError, ValueError) as error:
                        raise ValueError(f"{capture.bag}: {error}") from error
        finally:
            if dataset is not None:
                dataset.stop_image_writer()
                dataset.finalize()
        (stage / "meta" / "cs577_conversion.json").write_text(
            json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if output.exists():
            raise ValueError(f"output already exists: {output}")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new local dataset directory")
    parser.add_argument("--repo-id", default="local/cs577-gripper", help="LeRobot dataset identifier")
    parser.add_argument("--pose-frame", choices=("pico_origin", "table"), default="pico_origin")
    parser.add_argument("--episode", nargs=4, action="append", required=True,
                        metavar=("BAG", "GOPRO_MINUS_PICO_MS", "GOPRO_MINUS_TEENSY_MS", "TASK"),
                        help="capture directory or its bag directory, two signed relative delays, and task label")
    args = parser.parse_args()
    try:
        captures = []
        for path, camera_to_pico, camera_to_teensy, task in args.episode:
            bag = Path(path).expanduser().resolve()
            if (bag / "bag" / "metadata.yaml").is_file():
                bag /= "bag"
            if not (bag / "metadata.yaml").is_file():
                raise ValueError(f"no finalized ROS bag at {bag}")
            delays = float(camera_to_pico), float(camera_to_teensy)
            if not all(math.isfinite(delay) for delay in delays) or not task.strip():
                raise ValueError("provide finite relative delays and a nonempty task label")
            captures.append(Capture(bag, *delays, task.strip()))
        export_dataset(captures, args.output.expanduser().resolve(), args.repo_id, args.pose_frame)
        print(args.output.expanduser().resolve())
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"LeRobot export failed: {error}\n")


if __name__ == "__main__":
    main()
