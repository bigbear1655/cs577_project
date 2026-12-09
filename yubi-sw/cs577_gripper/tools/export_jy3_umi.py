"""Export the synchronized PICO/GoPro captures into UMI's single-arm Zarr schema."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from numcodecs import Blosc
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.export_lerobot import read_bag, synchronize
from cs577_gripper.policy_dataset import (
    aligned_encoder_streams, camera_aligned_runs, load_config, load_encoder_archive, split_pico_jumps,
)
from cs577_gripper.relative import vector_to_rotation
from diffusion_policy.common.replay_buffer import ReplayBuffer
from umi.common.cv_util import get_image_transform


IMAGE_KEY = "camera0_rgb"
IMAGE_SIZE = (224, 224)


def init_worker(config):
    global WORKER_CONFIG, ENCODER_ARCHIVE
    WORKER_CONFIG = config
    ENCODER_ARCHIVE = load_encoder_archive(config["aligned_encoders"])
    cv2.setNumThreads(1)


def convert_capture(capture):
    config = WORKER_CONFIG
    source = capture.bag.parent.name
    with TemporaryDirectory(prefix="jy3-umi-jpeg-") as work:
        streams, (height, width, _) = read_bag(capture.bag, Path(work), config["pose_frame"])
        streams = aligned_encoder_streams(streams, ENCODER_ARCHIVE, source)
        timelines, runs, _ = synchronize(streams, capture, fps=config["fps"])
        jumps = split_pico_jumps(timelines[1], config["max_pico_step_mm"])
        image_transform = get_image_transform((width, height), IMAGE_SIZE, bgr_to_rgb=True)
        episodes = []
        for _, indexes in runs:
            for frame_indexes, states in camera_aligned_runs(config, timelines, indexes[0]):
                if len(states) < config["min_episode_frames"]:
                    continue
                images = []
                for frame_index in frame_indexes:
                    path = timelines[0].values[frame_index]
                    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
                    if frame is None:
                        raise ValueError(f"cannot decode {source}/{path.name}")
                    images.append(image_transform(frame))
                xyz = states[:, :3].astype(np.float32)
                rot = vector_to_rotation(states[:, 3:9], "rot6d").as_rotvec().astype(np.float32)
                pose = np.concatenate([xyz, rot], axis=-1)
                episodes.append({
                    IMAGE_KEY: np.stack(images),
                    "robot0_eef_pos": xyz,
                    "robot0_eef_rot_axis_angle": rot,
                    "robot0_gripper_width": states[:, 9:13].astype(np.float32),
                    "robot0_demo_start_pose": np.repeat(pose[:1], len(pose), axis=0),
                    "robot0_demo_end_pose": np.repeat(pose[-1:], len(pose), axis=0),
                })
    return source, episodes, jumps


def export(config, output, workers):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    buffer = ReplayBuffer.create_empty_zarr(storage=zarr.MemoryStore())
    chunks = {IMAGE_KEY: (1, *IMAGE_SIZE, 3)}
    compressors = {IMAGE_KEY: Blosc(cname="lz4", clevel=3, shuffle=Blosc.SHUFFLE)}
    episode_sources, jump_report = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(config,)) as pool:
        for source, episodes, jumps in pool.map(convert_capture, config["captures"]):
            if not episodes:
                raise ValueError(f"{source}: no usable synchronized segment")
            for values in episodes:
                buffer.add_episode(values, chunks=chunks, compressors=compressors)
                episode_sources.append(source)
            jump_report.extend({"source": source, **jump} for jump in jumps)
            print(f"{source}: {[len(values[IMAGE_KEY]) for values in episodes]}", flush=True)
    buffer.meta.attrs.update({"fps": config["fps"], "source_episodes": episode_sources,
                              "motor_units": "rad", "motor_ids": [1, 2, 3, 4],
                              "pico_jumps": jump_report})
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / output.name
        with zarr.ZipStore(str(stage), mode="w") as store:
            buffer.save_to_store(store)
        stage.rename(output)
    print(f"{output}: {buffer.n_episodes} episodes, {buffer.n_steps} frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    config = load_config(ROOT / "config/jy3_umi.yaml")
    export(config, args.output.resolve(), args.workers)


if __name__ == "__main__":
    main()
