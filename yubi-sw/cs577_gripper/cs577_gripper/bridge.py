"""Publish timestamped PICO and motor samples from the gripper adapters."""

import json
import socket
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String


from .transforms import compose, grip_from_handheld_root, numbers, pose, urdf_grip_from_vr_controller


def controller_transform(packet):
    x, y, z = numbers(packet["position"], 3)
    qx, qy, qz, qw = numbers(packet["rotation"], 4)
    # Unity right/up/forward (left-handed) to ROS forward/left/up.
    return pose([z, -x, y, -qz, qx, -qy, qw])


def pose_message(transform, frame, stamp):
    msg = PoseStamped()
    msg.header.frame_id = frame
    msg.header.stamp = stamp
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, transform[0])
    q = msg.pose.orientation
    q.x, q.y, q.z, q.w = map(float, transform[1].as_quat())
    return msg


def text_message(data):
    return String(data=json.dumps(data, separators=(",", ":"), allow_nan=False))


class SensorBridge(Node):
    def __init__(self):
        super().__init__("sensor_bridge", namespace="/cs577")
        host = self.declare_parameter("bind_address", "127.0.0.1").value
        port = self.declare_parameter("port", 5577).value
        path = self.declare_parameter("calibration_file", "").value
        self.calibration = yaml.safe_load(Path(path).read_text()) if path else None
        if path:
            self.table_origin = pose(self.calibration["table_from_origin"])
            self.controller_gripper = pose(self.calibration["controller_from_gripper"])
            if not self.calibration["origin_id"] or self.calibration["side"] not in ("left", "right"):
                raise ValueError("calibration requires an origin_id and controller side")
        # PICO pose frame -> controller STL frame; defaults to the pico_grip link of handheld_gripper.urdf.
        alignment = self.declare_parameter("grip_from_vr_controller", urdf_grip_from_vr_controller()).value
        self.grip_from_body = grip_from_handheld_root(alignment)
        self.body = self.create_publisher(PoseStamped, "gripper/body_pose", 100)
        self.motor_raw = self.create_publisher(String, "motor/sample", 100)
        self.motor_rad = self.create_publisher(JointState, "motor/angles", 100)
        self.pico_raw = self.create_publisher(String, "pico/sample", 100)
        self.tracking = self.create_publisher(Bool, "pico/tracked", 50)
        self.controller = self.create_publisher(PoseStamped, "pico/controller_pose", 100)
        self.gripper = self.create_publisher(PoseStamped, "gripper/table_pose", 100)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.create_timer(0.004, self.receive)
        self.get_logger().info(f"Listening for gripper samples on {host}:{port}/udp")

    def receive(self):
        for _ in range(64):
            try:
                data = self.sock.recv(65535)
            except BlockingIOError:
                break
            now = self.get_clock().now()
            try:
                packet = json.loads(data)
                if not isinstance(packet, dict) or packet.get("v") != 1:
                    raise ValueError("expected a version 1 sample")
                if type(packet["seq"]) is not int or packet["seq"] < 0:
                    raise ValueError("invalid seq")
                if type(packet["source_ns"]) is not int or packet["source_ns"] < 0:
                    raise ValueError("invalid source_ns")
                packet["receive_ros_ns"] = now.nanoseconds
                if packet["kind"] == "pico":
                    self.publish_pico(packet, now.to_msg())
                elif packet["kind"] == "motor":
                    self.publish_motor(packet, now.to_msg())
                else:
                    raise ValueError("unknown sample kind")
            except (ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
                self.get_logger().warning(f"Invalid gripper sample: {exc}", throttle_duration_sec=2)

    def publish_motor(self, packet, stamp):
        names = packet["names"]
        if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
            raise ValueError("expected named motor channels")
        if len(set(names)) != len(names):
            raise ValueError("duplicate motor channel")
        numbers(packet["values"], len(names))
        units = packet["units"]
        if not isinstance(units, list) or len(units) != len(names) or not all(
            isinstance(unit, str) and unit for unit in units
        ):
            raise ValueError("one unit per motor channel required")
        angles = packet.get("angles_rad")
        if angles is not None:
            numbers(angles, len(names))
        self.motor_raw.publish(text_message(packet))
        if angles is not None:
            msg = JointState()
            msg.header.stamp = stamp
            msg.name = names
            msg.position = list(map(float, angles))
            self.motor_rad.publish(msg)

    def publish_pico(self, packet, stamp):
        if type(packet["tracked"]) is not bool or packet["side"] not in ("left", "right"):
            raise ValueError("expected a controller side and tracking flag")
        origin = packet["origin_id"]
        if not isinstance(origin, str) or not origin:
            raise ValueError("missing tracking origin identifier")
        if packet["tracked"]:
            transform = controller_transform(packet)
        calibrated = bool(self.calibration and origin == self.calibration["origin_id"]
                          and packet["side"] == self.calibration["side"])
        if calibrated:
            packet["calibration"] = self.calibration
        self.pico_raw.publish(text_message(packet))
        self.tracking.publish(Bool(data=packet["tracked"]))
        if packet["tracked"]:
            self.controller.publish(pose_message(transform, "pico_origin", stamp))
            if packet["side"] == "right":
                body_pose = compose(transform, self.grip_from_body)
                self.body.publish(pose_message(body_pose, "pico_origin", stamp))
            if calibrated:
                result = compose(compose(self.table_origin, transform), self.controller_gripper)
                self.gripper.publish(pose_message(result, "table", stamp))

    def destroy_node(self):
        self.sock.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SensorBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
