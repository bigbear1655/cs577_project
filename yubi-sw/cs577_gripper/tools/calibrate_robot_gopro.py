#!/usr/bin/env python3
"""Capture fixed Tag 5 and left Panda TCP pairs, then calibrate the robot GoPro mount."""

import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time
from urllib.request import ProxyHandler, build_opener

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper import CAMERA_IMAGE_TOPIC  # noqa: E402
from cs577_gripper.apriltag_pose import make_detector, solve_square  # noqa: E402
from cs577_gripper.calibration_teleop import LeftTeleop  # noqa: E402
from cs577_gripper.franka_tcp import left_tcp_poses, read_state  # noqa: E402
from cs577_gripper.hand_eye import mean_pose, pose_list, solve_calibration  # noqa: E402
from cs577_gripper.transforms import pose, tcp_from_camera  # noqa: E402


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def camera_config(path):
    params = yaml.safe_load(path.read_text())
    model = params["models"]["fisheye"]
    tag_sizes = yaml.safe_load((ROOT / "config/apriltag_sizes.yaml").read_text())
    return {"width": params["image_width"], "height": params["image_height"], "tag_id": 5,
            "tag_edge_m": tag_sizes["black_edge_mm"][5] / 1000,
            "matrix": np.array(model["camera_matrix"]["data"]).reshape(3, 3).tolist(),
            "distortion": model["distortion_coefficients"]["data"]}


@contextmanager
def camera_stream(address, existing):
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import CompressedImage

    from cs577_gripper.gopro import GoProReceiver

    if not existing:
        opener = build_opener(ProxyHandler({}))
        with opener.open(f"http://{address}:8080/gopro/webcam/status", timeout=4) as response:
            if json.load(response).get("status") != 1:
                raise RuntimeError("GoPro가 사용 중입니다. ROS 수신기를 쓰고 있으면 --existing-camera를 사용하세요.")

    args = ["--ros-args", "-p", f"address:={address}"] if not existing else []
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    subscriber = receiver = None
    try:
        subscriber = rclpy.create_node("calibration_frame_reader")
        queue = []

        def receive(msg):
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            queue[:] = [(stamp, bytes(msg.data))]

        topic = f"/cs577/{CAMERA_IMAGE_TOPIC}"
        subscriber.create_subscription(CompressedImage, topic, receive, 1)
        if not existing:
            receiver = GoProReceiver()

        def next_frame(timeout):
            queue.clear()
            rclpy.spin_once(subscriber, timeout_sec=timeout)
            return queue[0] if queue else None

        deadline = time.monotonic() + 10
        while next_frame(0.2) is None:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"{topic}에서 GoPro 프레임을 받지 못했습니다.")
        yield next_frame, lambda: subscriber.get_clock().now().nanoseconds
    finally:
        try:
            if receiver is not None:
                receiver.destroy_node()
        finally:
            if subscriber is not None:
                subscriber.destroy_node()
            rclpy.try_shutdown()


def robot_sample(robot):
    return pose(left_tcp_poses(read_state(robot, timeout=2))["policy_tcp_pose"])


def detect_frame(frame, detector, camera, matrix, distortion):
    stamp, jpeg = frame
    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != (camera["height"], camera["width"]):
        raise ValueError(f"GoPro 영상이 내참수의 {camera['width']}×{camera['height']} 해상도와 다릅니다.")
    corners, ids, _ = detector(gray)
    if ids is None:
        return None
    for i, points in zip(ids.ravel(), corners):
        if i != camera["tag_id"]:
            continue
        solved = solve_square(points, matrix, distortion, edge=camera["tag_edge_m"])
        if solved is not None:
            rvec, xyz, error = solved
            return {"stamp": stamp, "jpeg": jpeg, "camera_from_tag": (xyz, Rotation.from_rotvec(rvec)),
                    "corners_px": np.asarray(points).reshape(4, 2).tolist(), "max_reprojection_px": error}
    return None


def collect_sample(robot, next_frame, clock_ns, camera, detector):
    tcp = [robot_sample(robot)]
    start = time.monotonic()
    # Use still poses. Allow buffered webcam frames from the preceding movement to pass.
    settle_s = 1.0
    frame_not_before = clock_ns() + int(settle_s * 1e9)
    frames, stamps = [], set()
    next_robot = start + 0.2
    while time.monotonic() < start + settle_s + 0.65:
        frame = next_frame(0.10)
        if frame and frame[0] >= frame_not_before and frame[0] not in stamps and len(frames) < 10:
            frames.append(frame)
            stamps.add(frame[0])
        if time.monotonic() >= next_robot:
            tcp.append(robot_sample(robot))
            next_robot = time.monotonic() + 0.2
    tcp.append(robot_sample(robot))
    delta = max(np.linalg.norm(np.asarray(xyz) - tcp[0][0]) for xyz, _ in tcp)
    angle = max(np.degrees((tcp[0][1].inv() * r).magnitude()) for _, r in tcp)
    if delta > .001 or angle > .5:
        raise ValueError(f"촬영 중 TCP가 {delta*1000:.1f} mm, {angle:.2f}° 움직였습니다. 팔을 멈춘 뒤 다시 찍어 주세요.")
    matrix, distortion = (np.asarray(camera[k], dtype=float) for k in ("matrix", "distortion"))
    hits = [hit for frame in frames if (hit := detect_frame(frame, detector, camera, matrix, distortion)) is not None]
    if not hits:
        raise ValueError(f"정지 구간의 GoPro 프레임 {len(frames)}장 중 ID 5 pose를 얻지 못했습니다.")
    median = np.median([hit["camera_from_tag"][0] for hit in hits], axis=0)
    hit = min(hits, key=lambda item: np.linalg.norm(item["camera_from_tag"][0] - median))
    sample = {"image_stamp_ns": hit["stamp"], "base_from_policy_tcp": pose_list(mean_pose(tcp)),
              "camera_from_tag": pose_list(hit["camera_from_tag"]), "corners_px": hit["corners_px"],
              "max_reprojection_px": hit["max_reprojection_px"], "valid_camera_frames": len(hits),
              "tcp_translation_drift_mm": float(delta * 1000), "tcp_rotation_drift_deg": float(angle)}
    return sample, hit["jpeg"]


def solve(output):
    session = json.loads((output / "session.json").read_text())
    nominal = tcp_from_camera(ROOT / "hardware/robot_gripper_description/urdf/robot_gripper.urdf", "robot_gripper_root")
    result = solve_calibration(session["samples"], session["camera"], nominal)
    target = output / "calibration.json"
    write_json(target, result)
    print(json.dumps({k: result[k] for k in ("tcp_from_gopro_optical", "calibrated_fit", "nominal_fit", "heldout")},
                     ensure_ascii=False, indent=2))
    print(f"보정 결과: {target}")


def capture(args):
    if args.samples < 1:
        raise ValueError("사진 장수는 1 이상이어야 합니다.")
    if args.detector == "apriltag3" and importlib.util.find_spec("apriltag") is None:
        local_build = Path("/tmp/cs577-apriltag3-python-build")
        if local_build.is_dir():
            sys.path.insert(0, str(local_build))
    detector = make_detector(args.detector)
    camera = camera_config(args.intrinsics)
    output = args.output or ROOT / "reviews/jy/robot_camera_calibration" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "session.json"
    session = json.loads(path.read_text()) if path.exists() else {"camera": camera, "detector": args.detector, "samples": []}
    if (camera, args.detector) != (session["camera"], session["detector"]):
        raise ValueError("이 폴더의 기존 사진과 카메라 설정이 다릅니다. 다른 출력 폴더를 지정하세요.")
    write_json(path, session)
    count = lambda: len(session["samples"])
    print(f"저장 폴더: {output}", flush=True)
    if count() < args.samples:
        cv2.setNumThreads(1)
        with camera_stream(args.gopro, args.existing_camera) as (next_frame, clock_ns):
            teleop = LeftTeleop(args.robot, args.drb_root) if args.spacemouse else None
            if teleop:
                print("SpaceMouse 왼쪽 버튼을 누른 채 움직이면 왼팔을 조종합니다. 버튼을 놓고 Enter로 촬영하세요.", flush=True)
            try:
                while count() < args.samples:
                    try:
                        answer = input(f"[{count()}/{args.samples}] Enter 촬영 · q 종료/계산: ").strip().lower()
                    except EOFError:
                        break
                    if answer == "q":
                        break
                    if answer:
                        continue
                    try:
                        with teleop.paused() if teleop else nullcontext():
                            sample, jpeg = collect_sample(args.robot, next_frame, clock_ns, camera, detector)
                    except (ValueError, OSError) as exc:
                        print(exc, flush=True)
                        continue
                    sample["image"] = f"frame_{count()+1:03d}.jpg"
                    (output / sample["image"]).write_bytes(jpeg)
                    session["samples"].append(sample)
                    write_json(path, session)
                    print(f"저장: {sample['image']} · 태그 재투영 최대 {sample['max_reprojection_px']:.2f} px", flush=True)
            except KeyboardInterrupt:
                print("\n촬영을 종료했습니다.", flush=True)
            finally:
                if teleop:
                    teleop.close()
    if count() >= 6:
        solve(output)
    else:
        print(f"{count()}장을 저장했습니다. 최소 6장부터 같은 폴더를 지정해 이어서 촬영할 수 있습니다.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    record = modes.add_parser("capture", help="capture stationary GoPro and robot pose pairs")
    record.add_argument("--robot", required=True, help="Franka HTTP server base URL")
    record.add_argument("--gopro", default="172.27.161.51", help="GoPro USB network IP")
    record.add_argument("--intrinsics", type=Path, default=ROOT / "config/gopro_intrinsics.yaml")
    record.add_argument("--samples", type=int, default=12)
    record.add_argument("--output", type=Path, help="session folder; reuse to continue collecting")
    record.add_argument("--existing-camera", action="store_true", help="subscribe to the running GoPro ROS receiver")
    record.add_argument("--detector", choices=("apriltag3", "opencv"), default="apriltag3")
    record.add_argument("--spacemouse", action="store_true", help="enable left-arm teleop while the first button is held")
    record.add_argument("--drb-root", type=Path, default=Path.home() / "drb_ws/IsaacSim-Hil-Serl")
    fit = modes.add_parser("solve", help="solve again from existing samples")
    fit.add_argument("session", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "capture":
            capture(args)
        else:
            solve(args.session)
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
