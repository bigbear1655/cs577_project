"""Local episode recording services for a single handheld gripper."""

from collections import deque
from datetime import datetime, timezone
from fnmatch import fnmatchcase
import json
from pathlib import Path
from shutil import rmtree
from time import monotonic
from uuid import uuid4

import rclpy
import rosbag2_py as bag
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

from cs577_gripper import CAMERA_IMAGE_TOPIC, DEFAULT_OUTPUT_DIR, INPUT_TIMEOUT
from cs577_gripper.start_tag import StartTagGate


TOPICS = {
    "motor/sample": String,
    "motor/angles": JointState,
    "pico/sample": String,
    "pico/controller_pose": PoseStamped,
    "pico/tracked": Bool,
    "gripper/body_pose": PoseStamped,
    "gripper/table_pose": PoseStamped,
}
CAMERA_TOPICS = {
    CAMERA_IMAGE_TOPIC: CompressedImage,
    "camera/frame_timing": String,
}
RATE_WINDOW = 2.0
CAPTURE_GLOB = "????????T??????Z-????????"


def has_bag(folder):
    path = folder / "bag"
    metadata = path / "metadata.yaml"
    return (metadata.is_file() and metadata.stat().st_size > 0
            and any(file.is_file() and file.stat().st_size > 0 for file in path.glob("*.mcap")))


def capture_is_complete(folder):
    try:
        report = json.loads((folder / "capture_status.json").read_text(encoding="utf-8"))
        return isinstance(report, dict) and report.get("complete") is True and has_bag(folder)
    except (OSError, ValueError):
        return False


def topic_metadata(name, cls):
    fields = dict(name=name, type=f"{cls.__module__.split('.')[0]}/msg/{cls.__name__}",
                  serialization_format="cdr")
    try:
        return bag.TopicMetadata(**fields)
    except TypeError:
        # Newer rosbag2 bindings also require the numeric topic ID.
        return bag.TopicMetadata(id=0, **fields)


class EpisodeRecorder(Node):
    def __init__(self):
        super().__init__("episode", namespace="/cs577")
        self.output_base = Path(self.declare_parameter("output_dir", DEFAULT_OUTPUT_DIR).value).expanduser().resolve()
        self.validate_experiment_name(self.declare_parameter("experiment_name", "").value)
        self.required = set(self.declare_parameter("required_inputs", ["pico"]).value)
        self.camera_enabled = self.declare_parameter("camera_enabled", False).value or "camera" in self.required
        if self.camera_enabled:
            self.required.add("camera")
        if self.required - {"pico", "motor", "camera"}:
            raise ValueError("required_inputs accepts pico, motor and camera")
        tag_id = self.declare_parameter("start_tag_id", -1).value
        tag_family = self.declare_parameter("start_tag_family", "tag36h11").value
        tag_tolerance = self.declare_parameter("start_tag_tolerance", 0.25).value
        if tag_id < -1 or (tag_id >= 0 and not self.camera_enabled):
            raise ValueError("start_tag_id must be -1 or a nonnegative AprilTag ID with the camera enabled")
        self.start_tag = StartTagGate(tag_id, tag_family, tag_tolerance) if tag_id >= 0 else None
        self.last_sample = {}
        self.input_arrivals = {source: deque() for source in ("pico", "motor", "camera")}
        self.pico_tracking = False
        self.writer = None
        self.folder = None
        self.write_error = None
        self.metadata = []
        self.pending_camera = {}
        topics = {**TOPICS, **CAMERA_TOPICS} if self.camera_enabled else TOPICS
        for topic, cls in topics.items():
            name = self.resolve_topic_name(topic)
            self.metadata.append(topic_metadata(name, cls))
            self.create_subscription(cls, name, lambda msg, t=topic, n=name: self.receive(t, n, msg), 100)
        self.create_service(Trigger, "~/start", self.start)
        self.create_service(Trigger, "~/start_review", self.start_review)
        self.create_service(Trigger, "~/stop", self.stop)
        self.create_service(Trigger, "~/save", self.save)
        self.create_service(Trigger, "~/discard", self.discard)
        self.create_service(Trigger, "~/status", self.status)
        if self.start_tag is not None:
            self.create_service(Trigger, "~/register_start_tag", self.register_start_tag)
        self.add_on_set_parameters_callback(self.validate_parameters)

    @property
    def root(self):
        return self.output_base / self.get_parameter("experiment_name").value

    @property
    def drafts(self):
        return self.root / ".pending"

    def validate_experiment_name(self, name):
        if (name != name.strip() or name.startswith(".") or "/" in name or "\\" in name
                or not name.isprintable() and name or fnmatchcase(name, CAPTURE_GLOB)):
            raise ValueError("실험 이름에는 하위 경로, 숨김 이름, 에피소드 이름을 사용할 수 없습니다.")
        path = self.output_base / name
        if path.is_symlink() or (path.exists() and not path.is_dir()) or (path / ".pending").is_symlink():
            raise ValueError("실험 경로에 일반 폴더를 지정하세요.")

    def validate_parameters(self, parameters):
        for parameter in parameters:
            if parameter.name != "experiment_name":
                continue
            if parameter.type_ != Parameter.Type.STRING:
                return SetParametersResult(successful=False, reason="실험 이름을 문자열로 입력하세요.")
            if parameter.value == self.get_parameter("experiment_name").value:
                continue
            if self.writer is not None or self.pending_capture() is not None:
                return SetParametersResult(successful=False, reason="녹화를 마치고 저장 또는 폐기한 뒤 변경하세요.")
            try:
                self.validate_experiment_name(parameter.value)
            except (OSError, ValueError) as error:
                return SetParametersResult(successful=False, reason=str(error))
        return SetParametersResult(successful=True)

    def note_input(self, source, now):
        arrivals = self.input_arrivals[source]
        arrivals.append(now)
        while now - arrivals[0] > RATE_WINDOW:
            arrivals.popleft()

    def input_status(self, now):
        status = {}
        for source, arrivals in self.input_arrivals.items():
            rate = 0.0
            if source == "camera" and not self.camera_enabled:
                state = "disabled"
            elif not arrivals:
                state = "waiting"
            elif now - arrivals[-1] > INPUT_TIMEOUT:
                state = "stale"
            else:
                while now - arrivals[0] > RATE_WINDOW:
                    arrivals.popleft()
                duration = arrivals[-1] - arrivals[0]
                rate = (len(arrivals) - 1) / duration if duration else None
                if source == "pico" and not self.pico_tracking:
                    state = "untracked"
                elif now - self.last_sample.get(source, -float("inf")) > INPUT_TIMEOUT:
                    state = "invalid"
                else:
                    state = "ok"
            status[source] = {"state": state, "hz": rate}
        return status

    def receive(self, topic, name, msg):
        if topic in CAMERA_TOPICS:
            self.receive_camera(topic, name, msg)
            return
        source = None
        now = monotonic()
        if topic == "pico/tracked":
            self.note_input("pico", now)
            self.pico_tracking = msg.data
            if not msg.data:
                self.last_sample.pop("pico", None)
            elif not self.camera_enabled:
                source = "pico"
        elif topic == "gripper/body_pose" and self.camera_enabled:
            source = "pico"
        elif topic == "motor/sample":
            self.note_input("motor", now)
            source = "motor"
        if source:
            self.last_sample[source] = now
        if self.writer is not None and self.write_error is None:
            self.write(name, msg, self.get_clock().now().nanoseconds)
            if source in self.required and self.write_error is None:
                self.note_sample(source, now)

    def receive_camera(self, topic, name, msg):
        if topic == CAMERA_IMAGE_TOPIC:
            self.note_input("camera", monotonic())
            if not msg.data:
                return
            stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        else:
            try:
                stamp = json.loads(msg.data)["image_stamp_ns"]
                if type(stamp) is not int or stamp < 0:
                    raise ValueError("invalid image_stamp_ns")
            except (KeyError, TypeError, ValueError) as exc:
                self.get_logger().warning(f"Invalid camera timing: {exc}", throttle_duration_sec=2)
                return
        pair = self.pending_camera.setdefault(stamp, {})
        pair[topic] = (name, msg)
        if len(pair) != 2:
            if len(self.pending_camera) > 60:
                del self.pending_camera[next(iter(self.pending_camera))]
            return
        del self.pending_camera[stamp]
        now = monotonic()
        self.last_sample["camera"] = now
        if self.start_tag is not None and self.writer is None:
            self.start_tag.receive(pair[CAMERA_IMAGE_TOPIC][1].data, now)
        if self.writer is None or self.write_error is not None or stamp < self.start_ros_ns:
            return
        bag_stamp = self.get_clock().now().nanoseconds
        for topic in CAMERA_TOPICS:
            self.write(*pair[topic], bag_stamp)
        if self.write_error is None:
            self.note_sample("camera", now)

    def write(self, name, msg, stamp):
        if self.write_error is None:
            try:
                self.writer.write(name, serialize_message(msg), stamp)
            except (RuntimeError, OSError) as exc:
                self.write_error = str(exc)
                self.get_logger().error(f"Recording failed in {self.folder}: {exc}")

    def note_gap(self, source, now):
        previous = self.last_written[source]
        if now - previous > INPUT_TIMEOUT:
            self.gaps.append({"input": source, "from_elapsed_s": previous - self.started_at,
                              "to_elapsed_s": now - self.started_at})

    def note_sample(self, source, now):
        self.note_gap(source, now)
        self.last_written[source] = now
        self.counts[source] += 1

    def missing_inputs(self):
        now = monotonic()
        return [key for key in sorted(self.required)
                if now - self.last_sample.get(key, -float("inf")) > INPUT_TIMEOUT]

    def pending_capture(self):
        return min((folder for folder in self.drafts.glob(CAPTURE_GLOB)
                    if folder.is_dir() and not folder.is_symlink()), default=None)

    def start(self, request, response):
        return self.start_capture(self.root, response)

    def start_review(self, request, response):
        return self.start_capture(self.drafts, response)

    def register_start_tag(self, request, response):
        if self.writer is not None or self.pending_capture() is not None:
            response.message = "녹화를 마치고 저장 또는 폐기한 뒤 기준 위치를 등록하세요."
        else:
            experiment = self.get_parameter("experiment_name").value
            response.success, response.message = self.start_tag.register(experiment)
        return response

    def start_capture(self, parent, response):
        if self.writer is not None:
            response.message = f"Already recording {self.folder}"
            return response
        if self.pending_capture() is not None:
            response.message = "Save or discard the pending episode before recording again"
            return response
        missing = self.missing_inputs()
        if missing:
            response.message = "Waiting for fresh valid input: " + ", ".join(missing)
            return response
        if self.start_tag is not None:
            tag = self.start_tag.status(self.get_parameter("experiment_name").value)
            if not tag["ready"]:
                response.message = tag["message"]
                return response
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
        folder = parent / name
        try:
            folder.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            response.message = f"Could not create recording folder {folder}: {exc}"
            return response
        writer = None
        try:
            writer = bag.SequentialWriter()
            writer.open(bag.StorageOptions(uri=str(folder / "bag"), storage_id="mcap"),
                        bag.ConverterOptions("", ""))
            for metadata in self.metadata:
                writer.create_topic(metadata)
        except (OSError, RuntimeError) as exc:
            writer = None
            rmtree(folder, ignore_errors=True)
            response.message = f"Could not open recording {folder}: {exc}"
            self.get_logger().error(response.message)
            return response
        self.writer = writer
        self.folder = folder
        self.write_error = None
        self.pending_camera.clear()
        self.start_ros_ns = self.get_clock().now().nanoseconds
        self.started_at = monotonic()
        self.last_written = dict.fromkeys(self.required, self.started_at)
        self.counts = dict.fromkeys(sorted(self.required), 0)
        self.gaps = []
        response.success = True
        response.message = str(folder)
        return response

    def finish(self):
        writer, self.writer = self.writer, None
        if writer is None:
            return
        stopped_at = monotonic()
        try:
            if hasattr(writer, "close"):
                writer.close()
        except (OSError, RuntimeError) as exc:
            self.write_error = self.write_error or str(exc)
        del writer
        try:
            if not has_bag(self.folder):
                raise RuntimeError("bag metadata or MCAP file is empty")
        except (OSError, RuntimeError) as exc:
            self.write_error = self.write_error or str(exc)
        for source in self.counts:
            self.note_gap(source, stopped_at)
        missing = [source for source, count in self.counts.items() if not count]
        complete = not (self.write_error or missing or self.gaps)
        report = {"complete": complete, "required_sample_counts": self.counts,
                  "gaps": self.gaps, "write_error": self.write_error}
        report_path = self.folder / "capture_status.json"
        staged_report = report_path.with_suffix(".tmp")
        staged_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged_report.replace(report_path)
        if not complete and not self.write_error:
            affected = sorted(set(missing) | {gap["input"] for gap in self.gaps})
            self.write_error = "missing samples or gaps: " + ", ".join(affected)

    def stop(self, request, response):
        if self.writer is None:
            response.message = "No active episode"
            return response
        try:
            self.finish()
            response.success = self.write_error is None
            response.message = str(self.folder)
            if self.write_error is not None:
                response.message += f" (incomplete: {self.write_error})"
        except (OSError, RuntimeError) as exc:
            response.message = f"Could not finalize {self.folder}: {exc}"
        return response

    def save(self, request, response):
        return self.resolve_pending(response, keep=True)

    def discard(self, request, response):
        return self.resolve_pending(response, keep=False)

    def resolve_pending(self, response, keep):
        if self.writer is not None:
            response.message = "Stop recording before saving or discarding it"
            return response
        folder = self.pending_capture()
        if folder is None:
            response.message = "No pending episode"
            return response
        if keep and not capture_is_complete(folder):
            response.message = "The episode is incomplete and cannot be saved"
            return response
        try:
            if keep:
                destination = self.root / folder.name
                if destination.exists():
                    raise FileExistsError(destination)
                folder.rename(destination)
                response.message = str(destination)
            else:
                rmtree(folder)
                response.message = folder.name
        except OSError as exc:
            response.message = f"Could not {'save' if keep else 'discard'} {folder}: {exc}"
            return response
        response.success = True
        return response

    def status(self, request, response):
        folder, state = None, "idle"
        if self.writer is not None:
            folder = self.folder
            state = "recording" if folder.parent == self.drafts else "direct_recording"
        else:
            folder = self.pending_capture()
            if folder is not None:
                state = "review"
        now = monotonic()
        experiment = self.get_parameter("experiment_name").value
        saved = sum(capture_is_complete(path) for path in self.root.glob(CAPTURE_GLOB))
        response.message = json.dumps({
            "state": state,
            "saved": saved,
            "folder": str(folder) if folder is not None else None,
            "can_save": state == "review" and capture_is_complete(folder),
            "missing": self.missing_inputs(),
            "elapsed_s": int(now - self.started_at) if self.writer is not None else 0,
            "output_dir": str(self.root),
            "experiment_name": experiment,
            "inputs": self.input_status(now),
            "start_tag": (self.start_tag.status(experiment, check_current=state == "idle")
                          if self.start_tag is not None else None),
            "write_error": self.write_error if self.writer is not None else None,
        })
        response.success = True
        return response


def main(args=None):
    rclpy.init(args=args)
    node = EpisodeRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.finish()
        node.destroy_node()
        rclpy.try_shutdown()
