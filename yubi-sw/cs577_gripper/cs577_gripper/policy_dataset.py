"""Build a config-driven LeRobot policy dataset (Diffusion Policy / ACT) from CS577 bags.

Reuses the bag reading and clock synchronization of ``export_lerobot`` and
writes only the standard LeRobot keys:

  observation.images.<camera>  wrist camera video
  observation.state            absolute TCP pose (xyz + rotation) + gripper joints
  action                       the same layout ``action_offset`` frames ahead

Window lengths are intentionally not part of the dataset; they come from the
policy config at training time, where ``relative.RelativePoseDataset`` turns
each window into poses relative to the current TCP. See README.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import yaml

from .export_lerobot import ENCODERS, FPS, POSES, Capture, Sample, read_bag, synchronize
from .transforms import compose, handheld_root_from_tcp, pose
from .relative import LAYOUT_FILE, ROTATION_SIZES, rotation_to_vector, vector_to_rotation


# "tcp" = the tcp link of handheld_gripper.urdf (fingertip midpoint), the same frame as the tcp link
# of robot_gripper.urdf, so policy actions transfer to the robot. The others are raw recorded poses.
TCP_CHOICES = ("tcp", *POSES)

DEFAULTS = {
    "repo_id": "local/cs577-policy",
    "pose_frame": "pico_origin",
    "tcp": "tcp",
    "rotation": "rot6d",
    "joints": list(ENCODERS),
    "action_offset": 1,
    "fps": FPS,
    "match_camera_time": False,
    "max_pico_step_mm": None,
    "camera": {"name": "wrist", "resize": None},
    "min_episode_frames": 1,
}


def load_config(path):
    config = {**DEFAULTS, **(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})}
    config["camera"] = {**DEFAULTS["camera"], **(config.get("camera") or {})}
    if config["pose_frame"] not in ("pico_origin", "table"):
        raise ValueError("pose_frame must be pico_origin or table")
    if config["tcp"] not in TCP_CHOICES:
        raise ValueError(f"tcp must be one of {TCP_CHOICES}")
    if config["rotation"] not in ROTATION_SIZES:
        raise ValueError(f"rotation must be one of {sorted(ROTATION_SIZES)}")
    unknown = set(config["joints"]) - set(ENCODERS)
    if unknown or not config["joints"]:
        raise ValueError(f"joints must be a nonempty subset of {ENCODERS}")
    if int(config["action_offset"]) < 0:
        raise ValueError("action_offset must be >= 0")
    fps = config["fps"]
    if not isinstance(fps, int) or not 1 <= fps <= FPS:
        raise ValueError(f"fps must be an integer between 1 and {FPS}")
    jump_limit = config["max_pico_step_mm"]
    if jump_limit is not None and (not config["match_camera_time"] or not 0 < jump_limit < np.inf):
        raise ValueError("max_pico_step_mm requires match_camera_time and a positive finite limit")
    resize = config["camera"]["resize"]
    if resize is not None and (len(resize) != 2 or min(resize) <= 0):
        raise ValueError("camera.resize must be [height, width] or null")
    episodes = config.get("episodes") or []
    collection = config.get("collection")
    if collection:
        if episodes:
            raise ValueError("use either episodes or collection")
        directory = (Path(path).parent / Path(collection["directory"]).expanduser()).resolve()
        episodes = [{**collection, "bag": bag.parent} for bag in sorted(directory.glob("*/bag"))
                    if (bag / "metadata.yaml").is_file()]
    if not episodes:
        raise ValueError("config needs at least one finalized capture")
    if config.get("aligned_encoders"):
        config["aligned_encoders"] = (
            Path(path).parent / Path(config["aligned_encoders"]).expanduser()).resolve()
    captures = []
    for entry in episodes:
        bag = (Path(path).parent / Path(entry["bag"]).expanduser()).resolve()
        if (bag / "bag" / "metadata.yaml").is_file():
            bag /= "bag"
        if not (bag / "metadata.yaml").is_file():
            raise ValueError(f"no finalized ROS bag at {bag}")
        task = str(entry["task"]).strip()
        if not task:
            raise ValueError(f"{bag}: empty task label")
        captures.append(Capture(bag, float(entry["gopro_minus_pico_ms"]),
                                float(entry["gopro_minus_teensy_ms"]), task))
    config["captures"] = captures
    return config


def state_names(config):
    rotation = {"rot6d": [f"r{i}" for i in range(6)], "quat": ["qx", "qy", "qz", "qw"]}
    joint_coordinate = "motor" if config.get("aligned_encoders") else "pinion"
    return ["x", "y", "z", *rotation[config["rotation"]],
            *[f"{name}_{joint_coordinate}_rad" for name in config["joints"]]]


def image_shape(config, recorded_shape):
    resize = config["camera"]["resize"]
    return recorded_shape if resize is None else (int(resize[0]), int(resize[1]), 3)


def features(config, shape):
    names = state_names(config)
    vector = {"dtype": "float32", "shape": (len(names),), "names": names}
    return {
        f"observation.images.{config['camera']['name']}":
            {"dtype": "video", "shape": shape, "names": ["height", "width", "channels"]},
        "observation.state": vector,
        "action": dict(vector),
    }


def episode_states(config, timelines, indexes):
    _, pico, motor = timelines
    _, pico_indexes, motor_indexes = indexes
    slot = POSES.index("right_hand_root" if config["tcp"] == "tcp" else config["tcp"])
    poses = np.array([pico.values[i][slot] for i in pico_indexes], dtype=np.float64)
    joints = np.array([motor.values[i] for i in motor_indexes], dtype=np.float64)
    return encode_states(config, poses, joints)


def encode_states(config, poses, joints):
    if config["tcp"] == "tcp":
        poses = tcp_poses(poses, handheld_root_from_tcp())
    rotation = rotation_to_vector(vector_to_rotation(poses[:, 3:], "quat"), config["rotation"])
    joint_columns = [ENCODERS.index(name) for name in config["joints"]]
    return np.c_[poses[:, :3], rotation, joints[:, joint_columns]]


def tcp_poses(root_poses, root_from_tcp):
    """[xyz, quat xyzw] rows of handheld_root -> the same rows for the tcp link."""
    rows = []
    for row in root_poses:
        xyz, rotation = compose(pose([float(v) for v in row]), root_from_tcp)
        rows.append(np.r_[xyz, rotation.as_quat()])
    return np.array(rows, dtype=np.float64).reshape(len(root_poses), 7)


def aligned_encoder_streams(streams, archive, episode_id):
    """Attach calibrated commands to the original motor timestamp pairs."""
    start, stop = archive["offsets"][episode_id]
    stamps = zip(archive["source"][start:stop], archive["receive"][start:stop], strict=True)
    angles = dict(zip(stamps, archive["radians"][start:stop], strict=True))
    if len(angles) != stop - start or len(streams[2]) != stop - start:
        raise ValueError(f"{episode_id}: encoder archive and bag packet counts differ")
    motor = [Sample(p.source_ns, p.receive_ns, p.clock_id, angles.pop((p.source_ns, p.receive_ns)))
             for p in streams[2]]
    return streams[0], streams[1], motor


def load_encoder_archive(path):
    with np.load(path, allow_pickle=False) as data:
        offsets = data["episode_offsets"]
        return {
            "offsets": dict(zip(data["episode_ids"], zip(offsets[:-1], offsets[1:], strict=True), strict=True)),
            "source": data["source_time_ns"],
            "receive": data["receive_time_ns"],
            "radians": np.deg2rad(data["command_angles_deg"].astype(np.float64)),
        }


def interpolation_intervals(timeline, times):
    right = np.searchsorted(timeline.times, times, side="left")
    upper = np.minimum(right, len(timeline.times) - 1)
    exact = (right == upper) & np.isclose(timeline.times[upper], times, rtol=0, atol=1e-9)
    lower = np.maximum(right - 1, 0)
    lower[exact] = upper[exact]
    valid = exact | ((right > 0) & (right < len(timeline.times)))
    valid &= timeline.runs[lower] == timeline.runs[upper]
    valid &= np.array([timeline.values[a] is not None and timeline.values[b] is not None
                       for a, b in zip(lower, upper, strict=True)], dtype=bool)
    span = timeline.times[upper] - timeline.times[lower]
    weight = np.divide(times - timeline.times[lower], span,
                       out=np.zeros_like(times), where=valid & (span > 0))
    return valid, lower, upper, np.clip(weight, 0, 1)


def split_pico_jumps(pico, limit_mm):
    """Separate position discontinuities across consecutive native PICO packets."""
    positions = np.array([value[POSES.index("right_hand_root")][:3] if value is not None
                          else [np.nan] * 3 for value in pico.values])
    step_mm = np.linalg.norm(np.diff(positions, axis=0), axis=1) * 1000
    gap = np.diff(pico.times)
    transitions = np.diff(pico.runs) != 0
    jumps = (step_mm > limit_mm) & (gap <= 0.035) & ~transitions
    pico.runs = np.r_[0, np.cumsum(transitions | jumps)]
    return [{"time_s": float(pico.times[i + 1]), "step_mm": float(step_mm[i]),
             "interval_ms": float(gap[i] * 1000)} for i in np.flatnonzero(jumps)]


def camera_aligned_runs(config, timelines, camera_indexes):
    """Sample joint angles and TCP at each selected frame's corrected exposure time."""
    camera, pico, motor = timelines
    times = camera.times[camera_indexes]
    pico_ok, p0, p1, wp = interpolation_intervals(pico, times)
    motor_ok, m0, m1, wm = interpolation_intervals(motor, times)
    distinct = np.r_[True, np.diff(camera_indexes) > 0]
    usable = np.flatnonzero(pico_ok & motor_ok & distinct)
    if not len(usable):
        return
    boundaries = np.flatnonzero((np.diff(usable) != 1)
                                | (np.diff(pico.runs[p0[usable]]) != 0)
                                | (np.diff(motor.runs[m0[usable]]) != 0)) + 1
    slot = POSES.index("right_hand_root" if config["tcp"] == "tcp" else config["tcp"])
    for rows in np.split(usable, boundaries):
        lo = np.array([pico.values[i][slot] for i in p0[rows]])
        hi = np.array([pico.values[i][slot] for i in p1[rows]])
        left, right = Rotation.from_quat(lo[:, 3:]), Rotation.from_quat(hi[:, 3:])
        fraction = wp[rows, None]
        rotation = left * Rotation.from_rotvec((left.inv() * right).as_rotvec() * fraction)
        poses = np.c_[lo[:, :3] + fraction * (hi[:, :3] - lo[:, :3]), rotation.as_quat()]
        joints_lo = np.array([motor.values[i] for i in m0[rows]])
        joints_hi = np.array([motor.values[i] for i in m1[rows]])
        joints = joints_lo + wm[rows, None] * (joints_hi - joints_lo)
        yield camera_indexes[rows], encode_states(config, poses, joints)


def write_episode(dataset, config, camera, camera_indexes, states, shape, task):
    actions = states[np.minimum(np.arange(len(states)) + int(config["action_offset"]), len(states) - 1)]
    image_key = f"observation.images.{config['camera']['name']}"
    previous, rgb = None, None
    for row, camera_index in enumerate(camera_indexes):
        if camera_index != previous:
            with Image.open(camera.values[camera_index]) as jpeg:
                frame = jpeg.convert("RGB")
                if frame.size != (shape[1], shape[0]):
                    frame = frame.resize((shape[1], shape[0]), Image.BILINEAR)
                rgb = np.array(frame)
            previous = camera_index
        dataset.add_frame({
            "task": task,
            image_key: rgb,
            "observation.state": states[row].astype(np.float32),
            "action": actions[row].astype(np.float32),
        })
    dataset.save_episode()


def layout(config):
    rotation_size = ROTATION_SIZES[config["rotation"]]
    pose_size = 3 + rotation_size
    return {
        "pose_slice": [0, pose_size],
        "joint_slice": [pose_size, pose_size + len(config["joints"])],
        "rotation": config["rotation"],
        "names": state_names(config),
        "tcp": config["tcp"],
        "pose_frame": config["pose_frame"],
        "action_offset": int(config["action_offset"]),
        "fps": config["fps"],
        "match_camera_time": config["match_camera_time"],
        "max_pico_step_mm": config["max_pico_step_mm"],
        "image_key": f"observation.images.{config['camera']['name']}",
    }


def build(config, output):
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as error:
        raise RuntimeError(f"install the LeRobot export dependencies from the README ({error})") from error

    if output.exists():
        raise ValueError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    meta = {**layout(config), "repo_id": config["repo_id"], "episodes": [], "skipped": []}
    archive_path = config.get("aligned_encoders")
    archive = load_encoder_archive(archive_path) if archive_path else None
    if archive is not None:
        meta["aligned_encoders"] = str(archive_path)
    jump_limit = config["max_pico_step_mm"]
    if jump_limit is not None:
        meta["pico_jumps"] = []
    dataset, shape = None, None
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as work:
        stage = Path(work) / "dataset"
        try:
            for capture in config["captures"]:
                with TemporaryDirectory(dir=work, prefix="jpeg-") as images:
                    try:
                        streams, recorded = read_bag(capture.bag, Path(images), config["pose_frame"])
                        episode_id = capture.bag.parent.name
                        if archive is not None:
                            streams = aligned_encoder_streams(streams, archive, episode_id)
                        timelines, runs, _ = synchronize(streams, capture, fps=config["fps"])
                        if jump_limit is not None:
                            jumps = split_pico_jumps(timelines[1], jump_limit)
                            meta["pico_jumps"].extend({"source_capture": episode_id, **jump} for jump in jumps)
                        if dataset is None:
                            shape = image_shape(config, recorded)
                            dataset = LeRobotDataset.create(
                                repo_id=config["repo_id"], root=stage, fps=config["fps"], robot_type="cs577_gripper",
                                features=features(config, shape), vcodec="h264", encoder_threads=4,
                                image_writer_threads=4, video_backend="pyav",
                            )
                        for _, indexes in runs:
                            segments = (camera_aligned_runs(config, timelines, indexes[0])
                                        if config["match_camera_time"] else
                                        [(indexes[0], episode_states(config, timelines, indexes))])
                            for camera_indexes, states in segments:
                                length = len(states)
                                source = {"source_capture": episode_id, "length": length,
                                          "gopro_minus_pico_ms": capture.gopro_minus_pico_ms,
                                          "gopro_minus_teensy_ms": capture.gopro_minus_teensy_ms}
                                if length < int(config["min_episode_frames"]):
                                    meta["skipped"].append(source)
                                    continue
                                write_episode(dataset, config, timelines[0], camera_indexes, states, shape, capture.task)
                                meta["episodes"].append({"episode_index": len(meta["episodes"]),
                                                         "task": capture.task, **source})
                                print(f"{episode_id}: episode {len(meta['episodes']) - 1}, "
                                      f"{length} frames", flush=True)
                    except (KeyError, OSError, RuntimeError, ValueError) as error:
                        raise ValueError(f"{capture.bag}: {error}") from error
        finally:
            if dataset is not None:
                dataset.stop_image_writer()
                dataset.finalize()
        if not meta["episodes"]:
            raise ValueError("no episodes were written (check min_episode_frames)")
        (stage / LAYOUT_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="policy dataset YAML (see config/policy_dataset.yaml)")
    parser.add_argument("output", type=Path, help="new local dataset directory")
    args = parser.parse_args()
    try:
        build(load_config(args.config), args.output.expanduser().resolve())
        print(args.output.expanduser().resolve())
    except (OSError, RuntimeError, ValueError, KeyError, yaml.YAMLError) as error:
        parser.exit(1, f"policy dataset export failed: {error}\n")


if __name__ == "__main__":
    main()
