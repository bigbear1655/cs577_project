"""Read a HERO9 USB webcam stream and publish JPEG frames with timing metadata."""

from array import array
import fcntl
from fractions import Fraction
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import select
import signal
import subprocess
from threading import Event, Thread
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4
import zlib

import rclpy
from builtin_interfaces.msg import Time
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from . import CAMERA_IMAGE_TOPIC


class GoProReceiver(Node):
    def __init__(self):
        super().__init__("gopro_receiver", namespace="/cs577")
        self.address = IPv4Address(self.declare_parameter("address", "").value)
        self.api = build_opener(ProxyHandler({}))
        self.frames = self.create_publisher(CompressedImage, CAMERA_IMAGE_TOPIC, 10)
        self.timing = self.create_publisher(String, "camera/frame_timing", 30)
        self.shutdown_requested = Event()
        self.decoder = None
        self.last_stamp = 0
        self.reader = Thread(target=self.run)
        self.reader.start()

    def webcam(self, command):
        with self.api.open(f"http://{self.address}:8080/gopro/webcam/{command}", timeout=3) as response:
            state = json.load(response)
        if state.get("error") != 0:
            raise RuntimeError(f"GoPro webcam {command}: {state}")
        return state["status"]

    def run(self):
        state_home = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
        session_path = Path(state_home) / "cs577_gripper" / f"gopro-{self.address}.webcam"
        while not self.shutdown_requested.is_set():
            try:
                session_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with session_path.open("a+", encoding="ascii") as session:
                    # Only recover a session started by this collector, and never while it is in use.
                    fcntl.flock(session, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.receive_stream(session)
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                if not self.shutdown_requested.is_set() and self.context.ok():
                    self.get_logger().warning(f"GoPro {self.address}: {exc}", throttle_duration_sec=5)
            self.shutdown_requested.wait(2)

    def stop_webcam(self, session):
        if self.webcam("stop") != 1:
            raise RuntimeError("GoPro did not return to webcam standby")
        session.truncate(0)

    def receive_stream(self, session):
        if self.webcam("status") != 1:
            session.seek(0)
            if not session.read(1):
                raise RuntimeError("Webcam is busy. Close other GoPro webcam viewers.")
            self.stop_webcam(session)
        else:
            session.truncate(0)
        if self.shutdown_requested.is_set():
            return
        url = f"udp://0.0.0.0:8554?sources={self.address}&timeout=4000000&fifo_size=4096&reuse=0"
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb", buffering=0) as timing:
            # Tee the same encoded JPEG packet to the CRC/timestamp muxer and the byte pipe.
            try:
                decoder = subprocess.Popen([
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-copyts",
                    "-probesize", "262144", "-analyzeduration", "500000", "-f", "mpegts", "-i", url,
                    "-map", "0:v:0", "-c:v", "mjpeg", "-threads", "2", "-q:v", "4",
                    "-vsync", "0", "-enc_time_base", "1:90000",
                    "-f", "tee", f"[f=framecrc:flush_packets=1]pipe:{write_fd}|[f=mjpeg:flush_packets=1]pipe:1",
                ], stdout=subprocess.PIPE, pass_fds=(write_fd,), start_new_session=True)
                self.decoder = decoder
            finally:
                os.close(write_fd)
            try:
                if self.shutdown_requested.is_set():
                    return
                # A timed-out start request may still have started the camera.
                session.write("1")
                session.flush()
                try:
                    # HERO9: resolution 12 is 1080p and FOV 0 requests Wide.
                    self.webcam("start?res=12&fov=0")
                    self.read_frames(timing, decoder.stdout)
                finally:
                    try:
                        self.stop_webcam(session)
                    except (OSError, RuntimeError, ValueError, KeyError) as exc:
                        self.get_logger().warning(f"Could not stop GoPro webcam: {exc}")
            finally:
                self.decoder = None
                decoder.kill()
                decoder.wait()
                decoder.stdout.close()

    def read_frames(self, timing, video):
        stream_id = uuid4().hex
        time_base = None
        width, height = 0, 0
        seq = 0
        while not self.shutdown_requested.is_set() and self.context.ok():
            ready, _, _ = select.select([timing], [], [], 5)
            if not ready:
                raise RuntimeError("No GoPro video frames for 5 s")
            line = timing.readline()
            if not line:
                if self.shutdown_requested.is_set():
                    return
                raise RuntimeError("FFmpeg video stream ended")
            if line.startswith(b"#"):
                if line.startswith(b"#tb 0:"):
                    time_base = Fraction(line.split()[-1].decode("ascii"))
                elif line.startswith(b"#dimensions 0:"):
                    width, height = map(int, line.split()[-1].split(b"x"))
                continue
            received = self.get_clock().now().nanoseconds
            fields = line.split(b",")
            if len(fields) < 6 or time_base is None or not width or not height:
                raise ValueError("Invalid FFmpeg frame timing")
            pts = None if fields[2].strip() == b"N/A" else round(int(fields[2]) * time_base * 1_000_000_000)
            length = int(fields[4])
            jpeg = video.read(length)
            if len(jpeg) != length or zlib.adler32(jpeg, 0) != int(fields[5].strip(), 16):
                raise RuntimeError("JPEG frame did not match FFmpeg timing metadata")
            if self.shutdown_requested.is_set() or not self.context.ok():
                return
            if seq == 0:
                self.get_logger().info(f"GoPro webcam streaming {width}x{height} from {self.address}")
            # Assign a unique join timestamp and preserve the unmodified output time and PTS.
            stamp = max(received, self.last_stamp + 1)
            self.last_stamp = stamp
            sec, nanosec = divmod(stamp, 1_000_000_000)
            image = CompressedImage(format="bgr8; jpeg compressed bgr8", data=array("B", jpeg))
            image.header.stamp = Time(sec=sec, nanosec=nanosec)
            image.header.frame_id = "gopro_optical_frame"
            self.timing.publish(String(data=json.dumps({
                "stream_id": stream_id, "seq": seq, "image_stamp_ns": stamp, "pts_ns": pts,
                "receive_ros_ns": received, "receive_at": "ffmpeg_output",
                "width": width, "height": height,
            }, separators=(",", ":"))))
            self.frames.publish(image)
            seq += 1

    def destroy_node(self):
        self.shutdown_requested.set()
        decoder = self.decoder
        if decoder is not None:
            decoder.kill()
        self.reader.join()
        return super().destroy_node()


def main(args=None):
    shutdown_requested = False

    def request_shutdown(_signum, _frame):
        nonlocal shutdown_requested
        shutdown_requested = True

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    handlers = {
        sig: signal.signal(sig, request_shutdown) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    node = None
    try:
        node = GoProReceiver()
        while rclpy.ok() and not shutdown_requested:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            if node is not None:
                node.destroy_node()
        finally:
            rclpy.try_shutdown()
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
