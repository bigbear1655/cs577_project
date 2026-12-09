"""Open the D405 RGB stream and retain camera and host timestamps."""

from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition
import time

import numpy as np


@dataclass(frozen=True)
class ColorFrame:
    rgb: np.ndarray
    receive_ns: int
    device_ns: int
    timestamp_domain: str
    frame_number: int


def find_d405(rs, ctx, serial):
    cameras = [device for device in ctx.query_devices()
               if "D405" in device.get_info(rs.camera_info.name).upper()]
    if serial:
        cameras = [device for device in cameras if device.get_info(rs.camera_info.serial_number) == serial]
    if not cameras:
        raise RuntimeError("No RealSense D405 detected. Connect it to this workstation and retry.")
    if len(cameras) > 1:
        serials = ", ".join(device.get_info(rs.camera_info.serial_number) for device in cameras)
        raise RuntimeError(f"Multiple D405 cameras found ({serials}). Specify the camera serial number.")
    return cameras[0]


def rgb_profiles(rs, device):
    modes = set()
    for sensor in device.query_sensors():
        for profile in sensor.get_stream_profiles():
            if profile.stream_type() == rs.stream.color and profile.format() == rs.format.rgb8:
                video = profile.as_video_stream_profile()
                modes.add((video.width(), video.height(), video.fps()))
    return sorted(modes)


@contextmanager
def capture_rgb(rs, ctx, serial, width, height, fps, *, clock_ns=time.monotonic_ns):
    pipeline = rs.pipeline(ctx)
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
    condition = Condition()
    latest = None

    def receive(frame):
        nonlocal latest
        stamp_ns = clock_ns()
        image = frame.as_frameset().get_color_frame()
        if image:
            pixels = np.asanyarray(image.get_data()).copy()
            sample = ColorFrame(rgb=pixels, receive_ns=stamp_ns,
                                device_ns=round(image.get_timestamp() * 1_000_000),
                                timestamp_domain=str(image.get_frame_timestamp_domain()),
                                frame_number=image.get_frame_number())
            with condition:
                latest = sample
                condition.notify()

    def next_frame(timeout):
        nonlocal latest
        with condition:
            if not condition.wait_for(lambda: latest is not None, timeout):
                return None
            sample, latest = latest, None
            return sample

    pipeline.start(config, receive)
    try:
        yield next_frame
    finally:
        pipeline.stop()
