"""Prepare local video/encoder review files and serve them on loopback.

source /opt/ros/humble/setup.bash
python3 tools/review_jy.py --serve

Requires ffmpeg, ROS Python messages, numpy, scipy, and the Python mcap package.
Original bags are only read. Run --serve-only to reopen an existing export.
"""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("big_screw_JY", "big_screw_JY_1", "small_screw_JY")
VERSION = 1


def export_episode(episode, destination):
    import numpy as np
    from mcap.reader import make_reader
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String

    sys.path.insert(0, str(ROOT))
    from cs577_gripper.export_lerobot import Sample, fit_clock

    files = sorted((episode / "bag").glob("*.mcap"))
    fingerprint = [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in files]
    if not files:
        raise ValueError(f"No MCAP files: {episode}")
    existing = destination / "data.json"
    if existing.exists() and (destination / "video.mp4").exists():
        previous = json.loads(existing.read_text())
        if previous.get("version") == VERSION and previous.get("fingerprint") == fingerprint:
            return previous["summary"]

    motor, camera, images = [], [], {}
    topics = ["/cs577/motor/sample", "/cs577/camera/frame_timing", "/cs577/camera/image_raw/compressed"]
    for path in files:
        with path.open("rb") as stream:
            for _, channel, message in make_reader(stream, validate_crcs=True).iter_messages(topics=topics):
                if channel.topic == topics[2]:
                    msg = deserialize_message(message.data, CompressedImage)
                    stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
                    if stamp in images:
                        raise ValueError(f"Duplicate image timestamp: {episode}")
                    images[stamp] = bytes(msg.data)
                else:
                    packet = json.loads(deserialize_message(message.data, String).data)
                    (motor if channel.topic == topics[0] else camera).append(packet)
    if len(motor) < 2 or len(camera) < 2:
        raise ValueError(f"Insufficient sensor samples: {episode}")
    if len({p["clock_segment"] for p in motor}) != 1 or len({p["stream_id"] for p in camera}) != 1:
        raise ValueError(f"Clock resets require separate review segments: {episode}")
    if len(camera) != len(images) or {p["image_stamp_ns"] for p in camera} != images.keys():
        raise ValueError(f"Camera/image pairing mismatch: {episode}")
    motor.sort(key=lambda p: p["source_ns"])
    camera.sort(key=lambda p: p["pts_ns"])
    origin = min(p["receive_ros_ns"] for p in motor + camera)
    mt = fit_clock([Sample(p["source_ns"], p["receive_ros_ns"], p["clock_segment"], None) for p in motor], origin)
    ct = fit_clock([Sample(p["pts_ns"], p["receive_ros_ns"], p["stream_id"], None) for p in camera], origin)
    values = np.array([[dict(zip(p["names"], p["values"]))[f"enc{i}"] for i in range(1, 5)] for p in motor])
    if not np.isfinite(values).all() or np.any(np.diff(mt) <= 0) or np.any(np.diff(ct) <= 0):
        raise ValueError(f"Invalid encoder values or non-increasing time: {episode}")
    period = float(np.median(np.diff([p["pts_ns"] for p in camera]))) / 1e9
    # The review video has one encoded frame for each source image. Its frame index
    # maps back to ct, so even source gaps are visible on the sensor time axis.
    fps = 1 / period
    delta = np.diff(values, axis=0)
    events = []
    for index, channel in zip(*np.where(np.abs(delta) > 500)):
        events.append({"time": round(float(mt[index + 1]), 6), "channel": int(channel),
                       "delta": int(delta[index, channel]),
                       "dt_ms": round((motor[index + 1]["source_ns"] - motor[index]["source_ns"]) / 1e6, 3)})
    summary = {"group": episode.parent.name, "episode": episode.name,
               "duration": round(len(camera) / fps, 3), "frames": len(camera),
               "motor_samples": len(motor), "events": len(events),
               "max_step": np.abs(delta).max(axis=0).astype(int).tolist()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".building-") as temp:
        stage = Path(temp)
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "image2pipe", "-vcodec", "mjpeg",
                   "-framerate", str(fps), "-i", "pipe:0", "-an", "-vf", "scale=960:-2", "-c:v", "libx264",
                   "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p", "-threads", "2",
                   "-movflags", "+faststart", str(stage / "video.mp4")]
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
            try:
                for p in camera:
                    process.stdin.write(images[p["image_stamp_ns"]])
                process.stdin.close()
                if process.wait() != 0:
                    raise RuntimeError("ffmpeg failed")
            except BaseException:
                process.kill()
                process.wait()
                errors.seek(0)
                print(errors.read().decode(errors="replace"), file=sys.stderr)
                raise
        payload = {"version": VERSION, "fingerprint": fingerprint, "summary": summary, "fps": fps,
                   "motor_time": np.round(mt, 6).tolist(), "camera_time": np.round(ct, 6).tolist(),
                   "values": values.tolist(), "events": events,
                   "timing": "Device clocks fitted to host receive time; physical camera latency is not calibrated."}
        (stage / "data.json").write_text(json.dumps(payload, separators=(",", ":")))
        destination.mkdir(exist_ok=True)
        for name in ("video.mp4", "data.json"):
            (stage / name).replace(destination / name)
    return summary


class ReviewHandler(SimpleHTTPRequestHandler):
    """Single byte ranges allow immediate seeking in the review videos."""

    def send_head(self):
        self.byte_range = None
        path = Path(self.translate_path(self.path))
        header = self.headers.get("Range")
        if header and path.is_file():
            size = path.stat().st_size
            try:
                unit, requested = header.split("=", 1)
                left, right = requested.split("-", 1)
                if unit != "bytes" or "," in requested:
                    raise ValueError
                if left:
                    start, end = int(left), min(int(right) if right else size - 1, size - 1)
                else:
                    start, end = max(0, size - int(right)), size - 1
                if not 0 <= start <= end < size:
                    raise ValueError
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            stream = path.open("rb")
            stream.seek(start)
            self.byte_range = end - start + 1
            self.send_response(206)
            self.send_header("Content-Type", self.guess_type(str(path)))
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(self.byte_range))
            self.end_headers()
            return stream
        return super().send_head()

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def copyfile(self, source, outputfile):
        try:
            if self.byte_range is None:
                return super().copyfile(source, outputfile)
            remaining = self.byte_range
            while remaining:
                block = source.read(min(remaining, 65536))
                if not block:
                    break
                outputfile.write(block)
                remaining -= len(block)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reviews" / "jy")
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--serve-only", action="store_true")
    parser.add_argument("--port", type=int, default=8776)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for path in (ROOT / "tools" / "review_viewer").iterdir():
        if path.is_file():
            shutil.copyfile(path, output / path.name)
    if not args.serve_only:
        episodes = [p.parent for g in args.groups for p in sorted((ROOT / "data" / g).glob("*/capture_status.json"))]
        manifest = []
        for index, episode in enumerate(episodes, 1):
            summary = export_episode(episode, output / episode.parent.name / episode.name)
            manifest.append(summary)
            print(f"[{index}/{len(episodes)}] {episode.parent.name}/{episode.name}", flush=True)
        (output / "manifest.json").write_text(json.dumps(manifest))
    if not (output / "manifest.json").exists():
        parser.error("No exported manifest; run without --serve-only first")
    if args.serve or args.serve_only:
        with ThreadingHTTPServer(("127.0.0.1", args.port), partial(ReviewHandler, directory=str(output))) as server:
            print(f"Review: http://127.0.0.1:{args.port} (Ctrl+C to stop)", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
