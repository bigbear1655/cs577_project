"""Import one GoPro SD chapter and its optional video/ROS time correspondences."""

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def import_clip(episode, clip, sync):
    if not (episode / "bag" / "metadata.yaml").is_file():
        raise ValueError("expected a finalized episode directory with bag/metadata.yaml")
    if clip.suffix.lower() != ".mp4" or not clip.is_file():
        raise ValueError("expected an existing GoPro MP4")
    media = episode / "gopro"
    media.mkdir(exist_ok=True)
    destination = media / clip.name
    if destination.exists():
        raise ValueError(f"already imported: {destination}")
    with TemporaryDirectory(dir=media) as work:
        staging = Path(work) / "clip"
        staging.mkdir()
        copied = staging / clip.name
        shutil.copyfile(clip, copied)
        result = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,time_base,start_time,duration,avg_frame_rate",
            "-of", "json", str(copied),
        ], text=True, check=True, stdout=subprocess.PIPE)
        streams = json.loads(result.stdout)["streams"]
        if not streams:
            raise ValueError("no video stream in MP4")
        anchors = [{"video_elapsed_s": float(t), "ros_ns": int(ns)} for t, ns in sync]
        duration = float(streams[0]["duration"])
        for i, point in enumerate(anchors):
            t, ns = point["video_elapsed_s"], point["ros_ns"]
            if not math.isfinite(t) or not 0 <= t < duration or ns <= 0:
                raise ValueError("sync anchor outside clip or invalid ROS timestamp")
            if i and (t <= anchors[i-1]["video_elapsed_s"] or ns <= anchors[i-1]["ros_ns"]):
                raise ValueError("sync anchors must increase in both clocks")
        metadata = {"file": clip.name, "video_stream": streams[0], "sync_anchors": anchors}
        (staging / "clip.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staging.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("mp4", type=Path)
    parser.add_argument("--sync", nargs=2, metavar=("VIDEO_ELAPSED_S", "ROS_NS"),
                        action="append", default=[])
    args = parser.parse_args()
    try:
        print(import_clip(args.episode.resolve(), args.mp4.resolve(), args.sync))
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Could not import GoPro clip: {error}\n")
