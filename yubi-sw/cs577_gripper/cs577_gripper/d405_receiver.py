"""Publish RealSense D405 RGB JPEGs and their matching clock data."""

from array import array
import json
import signal
from threading import Event
from time import monotonic
from uuid import uuid4

import cv2
import rclpy
from builtin_interfaces.msg import Time
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from . import CAMERA_IMAGE_TOPIC
from .realsense import capture_rgb, find_d405, rgb_profiles


class D405Receiver(Node):
    def __init__(self):
        super().__init__("d405_receiver", namespace="/cs577")
        self.serial = self.declare_parameter("serial", "").value
        self.width = self.declare_parameter("width", 640).value
        self.height = self.declare_parameter("height", 480).value
        self.fps = self.declare_parameter("fps", 30).value
        self.jpeg_quality = self.declare_parameter("jpeg_quality", 90).value
        if min(self.width, self.height, self.fps) <= 0 or not 1 <= self.jpeg_quality <= 100:
            raise ValueError("D405 dimensions and FPS must be positive, with JPEG quality from 1 to 100")
        self.frames = self.create_publisher(CompressedImage, CAMERA_IMAGE_TOPIC, 10)
        self.timing = self.create_publisher(String, "camera/frame_timing", 30)
        self.last_stamp = 0

    def run(self, rs, stopped):
        ctx = rs.context()
        mode = self.width, self.height, self.fps
        while not stopped.is_set() and self.context.ok():
            try:
                device = find_d405(rs, ctx, self.serial)
                serial = device.get_info(rs.camera_info.serial_number)
                modes = rgb_profiles(rs, device)
                if mode not in modes:
                    raise ValueError(f"D405 does not support RGB8 {mode}. Available modes: {modes}")
                clock = self.get_clock()
                with capture_rgb(rs, ctx, serial, *mode, clock_ns=lambda: clock.now().nanoseconds) as next_frame:
                    self.get_logger().info(f"D405 {serial} streaming RGB {self.width}x{self.height} at {self.fps} fps")
                    self.receive_frames(next_frame, stopped)
            except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                if not stopped.is_set() and self.context.ok():
                    self.get_logger().warning(f"D405: {exc}", throttle_duration_sec=5)
            stopped.wait(2)

    def receive_frames(self, next_frame, stopped):
        stream_id, seq, previous = uuid4().hex, 0, None
        deadline = monotonic() + 5
        while not stopped.is_set() and self.context.ok():
            rclpy.spin_once(self, timeout_sec=0)
            frame = next_frame(.1)
            if frame is None:
                if monotonic() >= deadline:
                    raise RuntimeError("No D405 RGB frames for 5 s")
                continue
            if stopped.is_set() or not self.context.ok():
                return
            if previous is not None:
                previous_ns, previous_domain, previous_number = previous
                if (frame.device_ns <= previous_ns or frame.timestamp_domain != previous_domain
                        or frame.frame_number <= previous_number):
                    stream_id, seq = uuid4().hex, 0
            self.publish_frame(frame, stream_id, seq)
            previous = frame.device_ns, frame.timestamp_domain, frame.frame_number
            seq += 1
            deadline = monotonic() + 5

    def publish_frame(self, frame, stream_id, seq):
        bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            raise RuntimeError("Could not encode a D405 RGB frame as JPEG")
        stamp = max(frame.receive_ns, self.last_stamp + 1)
        self.last_stamp = stamp
        seconds, nanoseconds = divmod(stamp, 1_000_000_000)
        height, width = frame.rgb.shape[:2]
        image = CompressedImage(format="bgr8; jpeg compressed bgr8", data=array("B", jpeg.tobytes()))
        image.header.stamp = Time(sec=seconds, nanosec=nanoseconds)
        image.header.frame_id = "d405_color_optical_frame"
        self.timing.publish(String(data=json.dumps({
            "stream_id": stream_id, "seq": seq, "image_stamp_ns": stamp, "pts_ns": frame.device_ns,
            "receive_ros_ns": frame.receive_ns, "receive_at": "realsense_sdk",
            "camera_source": "realsense_d405_rgb", "timestamp_domain": frame.timestamp_domain,
            "camera_frame_number": frame.frame_number, "width": width, "height": height,
        }, separators=(",", ":"))))
        self.frames.publish(image)


def main(args=None):
    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise SystemExit("D405 collection requires pyrealsense2 for the ROS Python interpreter.") from exc
    cv2.setNumThreads(1)
    stopped = Event()

    def request_shutdown(_signum, _frame):
        stopped.set()

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    handlers = {sig: signal.signal(sig, request_shutdown) for sig in (signal.SIGINT, signal.SIGTERM)}
    node = None
    try:
        node = D405Receiver()
        node.run(rs, stopped)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
