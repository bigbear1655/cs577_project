"""Read the latest RGB frame from the GoPro's low-latency USB webcam stream."""

from contextlib import ExitStack, contextmanager, suppress
import fcntl
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Condition, Event, Thread
import time
from urllib.request import ProxyHandler, build_opener

import numpy as np

from cs577_gripper.gopro_ts import GoProFrameBoundary


MODES = {"480p": (4, 848, 480), "720p": (7, 1280, 720), "1080p": (12, 1920, 1080)}


@contextmanager
def low_latency_camera(address, mode, *, early_frames=False):
    address = IPv4Address(address)
    code, width, height = MODES[mode]
    if early_frames and mode != "480p":
        raise ValueError("Early GoPro frame release requires --camera-mode 480p")
    opener = build_opener(ProxyHandler({}))

    def webcam(command):
        with opener.open(f"http://{address}:8080/gopro/webcam/{command}", timeout=3) as response:
            reply = json.load(response)
        if reply.get("error") != 0:
            raise RuntimeError(f"GoPro {command}: {reply}")
        return reply["status"]

    state_home = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    session_file = state_home / "cs577_gripper" / f"gopro-{address}.webcam"
    session_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with session_file.open("a+", encoding="ascii") as session, ExitStack() as resources:
        fcntl.flock(session, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if webcam("status") != 1:
            raise RuntimeError("GoPro already in use. Stop the webcam or use --existing-camera for its ROS topic.")

        url = f"udp://0.0.0.0:8554?sources={address}&timeout=4000000&fifo_size=4096&reuse=0"
        if early_frames:
            receiver = resources.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            receiver.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 512 * 1024)
            receiver.bind(("0.0.0.0", 8554))
            receiver.settimeout(.2)
            url = "pipe:0"
        # Skip the input parser's extra frame of lookahead on the GoPro stream.
        command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-copyts",
                   "-fflags", "nobuffer+noparse+nofillin", "-flags", "low_delay", "-threads", "1",
                   "-probesize", "65536", "-analyzeduration", "100000", "-f", "mpegts", "-i", url,
                   "-map", "0:v:0", "-an", "-c:v", "rawvideo", "-threads", "1", "-pix_fmt", "rgb24",
                   "-vf", f"scale={width}:{height}:flags=fast_bilinear", "-vsync", "0",
                   "-flush_packets", "1", "-f", "rawvideo", "pipe:1"]
        decoder = subprocess.Popen(command, stdin=subprocess.PIPE if early_frames else None,
                                   stdout=subprocess.PIPE)
        condition = Condition()
        stopped = Event()
        latest, previous_stamp, error = None, None, None
        frame_length = width * height * 3

        def feed_decoder():
            nonlocal error
            boundary = GoProFrameBoundary()
            camera_ip = str(address)
            try:
                while not stopped.is_set():
                    try:
                        datagram, source = receiver.recvfrom(65535)
                    except socket.timeout:
                        continue
                    if source[0] == camera_ip:
                        packets = boundary.feed(datagram)
                        if packets:
                            decoder.stdin.write(packets)
                            decoder.stdin.flush()
            except (OSError, RuntimeError) as exc:
                if not stopped.is_set():
                    with condition:
                        error = exc
                        condition.notify_all()

        def read():
            nonlocal latest, error
            try:
                while True:
                    data = decoder.stdout.read(frame_length)
                    stamp = time.monotonic_ns()
                    if len(data) != frame_length:
                        raise RuntimeError("The low-latency GoPro stream ended")
                    frame = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
                    with condition:
                        latest = stamp, frame
                        condition.notify()
            except (OSError, RuntimeError, ValueError) as exc:
                with condition:
                    error = exc
                    condition.notify()

        def next_frame(timeout):
            nonlocal previous_stamp
            with condition:
                condition.wait_for(lambda: error is not None or
                                   (latest is not None and latest[0] != previous_stamp), timeout=timeout)
                if error is not None:
                    raise RuntimeError(str(error)) from error
                if latest is None or latest[0] == previous_stamp:
                    return None
                previous_stamp = latest[0]
                return latest

        reader = Thread(target=read, daemon=True)
        reader.start()
        feeder = None
        if early_frames:
            feeder = Thread(target=feed_decoder, daemon=True)
            feeder.start()
        try:
            session.seek(0)
            session.truncate(0)
            session.write("1")
            session.flush()
            webcam(f"start?res={code}&fov=0")
            source = "early frame release" if early_frames else "standard demux"
            print(f"GoPro low-latency RGB {width}x{height} from {address} ({source})", file=sys.stderr, flush=True)
            yield next_frame, time.monotonic_ns
        finally:
            stopped.set()
            try:
                if decoder.poll() is None:
                    decoder.kill()
                decoder.wait()
                reader.join()
                if feeder is not None:
                    feeder.join()
                    with suppress(BrokenPipeError):
                        decoder.stdin.close()
                decoder.stdout.close()
            finally:
                if webcam("stop") == 1:
                    session.truncate(0)
