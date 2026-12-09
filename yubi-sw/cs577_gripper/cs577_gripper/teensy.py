"""Read the handheld encoder firmware's USB serial stream into the sensor bridge."""

from time import monotonic
from uuid import uuid4

import rclpy
from rclpy.node import Node
import serial

from .motor import MotorInput


CHANNELS = ["enc1", "enc2", "enc3", "enc4"]
UINT32 = 1 << 32


class TeensyReader(Node):
    def __init__(self):
        super().__init__("teensy_reader", namespace="/cs577")
        self.path = self.declare_parameter("serial_port", "").value
        if not self.path:
            raise ValueError("serial_port must identify the Teensy USB serial device")
        address = self.declare_parameter("bridge_address", "127.0.0.1").value
        port = self.declare_parameter("port", 5577).value
        self.output = MotorInput("127.0.0.1" if address == "0.0.0.0" else address, port)
        self.serial = None
        self.retry_at = 0.0
        self.pending = b""
        self.create_timer(0.004, self.read_serial)

    def new_clock_segment(self):
        self.segment = uuid4().hex
        self.previous_seq = None
        self.previous_us = 0
        self.wrap_us = 0

    def read_serial(self):
        try:
            if self.serial is None:
                if monotonic() < self.retry_at:
                    return
                self.serial = serial.Serial(self.path, 115200, timeout=0, exclusive=True)
                self.pending = b""
                self.new_clock_segment()
                self.get_logger().info(f"Reading Teensy encoders on {self.path}")
            chunk = self.serial.read(min(self.serial.in_waiting, 16384))
        except (serial.SerialException, OSError) as exc:
            if self.serial is not None:
                self.serial.close()
                self.serial = None
            self.retry_at = monotonic() + 2
            self.get_logger().warning(f"Teensy {self.path}: {exc}", throttle_duration_sec=5)
            return
        if not chunk:
            return
        lines = (self.pending + chunk).split(b"\n")
        self.pending = lines.pop()
        if len(self.pending) > 256:
            self.pending = b""
        for line in lines:
            if line.startswith(b"E,"):
                self.publish_line(line)

    def publish_line(self, line):
        try:
            seq, t_us, c1, c2, c3, c4 = map(int, line[2:].split(b","))
            if not (0 <= seq < UINT32 and 0 <= t_us < UINT32):
                raise ValueError("sequence and microsecond clock must be uint32")
        except ValueError as exc:
            self.get_logger().warning(f"Malformed Teensy sample: {exc}", throttle_duration_sec=2)
            return
        if self.previous_seq is not None:
            # Serial preserves order. Distinguish a reset from normal uint32 rollover.
            if (seq - self.previous_seq) % UINT32 >= UINT32 // 2:
                self.new_clock_segment()
            elif t_us < self.previous_us:
                self.wrap_us += UINT32
        self.previous_seq, self.previous_us = seq, t_us
        self.output.publish(source_ns=(self.wrap_us + t_us) * 1000,
                            names=CHANNELS, values=[c1, c2, c3, c4], units=["count"] * 4,
                            device_seq=seq, teensy_us=t_us, clock_segment=self.segment)

    def destroy_node(self):
        if self.serial is not None:
            self.serial.close()
        self.output.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = TeensyReader()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
