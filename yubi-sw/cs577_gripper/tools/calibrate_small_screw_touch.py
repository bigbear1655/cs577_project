"""Measure the seated small screw center with XYZ-only SpaceMouse teleop."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from functools import partial
import importlib.util
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.apriltag_pose import make_detector, solve_square  # noqa: E402
from cs577_gripper.calibration_teleop import LeftTeleop  # noqa: E402
from cs577_gripper.franka_tcp import desk_to_policy_tcp, left_tcp_poses, read_state  # noqa: E402
from cs577_gripper.hand_eye import pose_list  # noqa: E402
from cs577_gripper.transforms import compose, inverse, pose  # noqa: E402
from tools.calibrate_robot_gopro import camera_stream, write_json  # noqa: E402


DEFAULT_HAND_EYE = ROOT / "reviews/jy/robot_camera_calibration/20261206T122328Z/calibration.json"
DEFAULT_OUTPUT = ROOT / "reviews/jy/robot_camera_calibration/screw_touch"
DOWN_DESK_XYZW = (1., 0., 0., 0.)
ALIGN_SPEED_DEG_S = 15.
# DRB real_pick_panda_ours/config_real.yml uses these XYZ scales at 10 Hz.
DRB_HZ = 10.
DRB_XYZ_STEP_M = np.array([.03, .03, .04])
DRB_DEADZONE = .03
TAG_IDS = (4, 5)


def read_desk(robot):
    return left_tcp_poses(read_state(robot, timeout=2))["desk_tcp_pose"]


def rotation_distance_deg(first, second):
    return float(np.degrees((first.inv() * second).magnitude()))


def fixed_orientation_step(actual, sample, *, xyz_step_m):
    align_only = bool(sample.buttons and sample.buttons[0])
    if align_only:
        xyz = actual[:3]
    else:
        axes = np.array([sample.y, -sample.x, sample.z])
        if not np.isfinite(axes).all():
            raise ValueError("잘못된 SpaceMouse 입력입니다.")
        axes[np.abs(axes) < DRB_DEADZONE] = 0.
        if not axes.any():
            return None
        xyz = (np.asarray(actual[:3]) + np.clip(axes, -1., 1.) * xyz_step_m).tolist()
    current = Rotation.from_quat(actual[3:])
    desired = Rotation.from_quat(DOWN_DESK_XYZW)
    delta = (desired * current.inv()).as_rotvec()
    angle = np.linalg.norm(delta)
    max_step = np.deg2rad(ALIGN_SPEED_DEG_S) / DRB_HZ
    if angle <= max_step:
        return [*xyz, *DOWN_DESK_XYZW]
    rotation = Rotation.from_rotvec(delta * (max_step / angle)) * current
    return [*xyz, *rotation.as_quat().tolist()]


def summarize_poses(poses):
    xyz = np.array([p for p, _ in poses])
    rotations = Rotation.from_quat([r.as_quat() for _, r in poses])
    center = np.median(xyz, axis=0), rotations.mean()
    return center, {
        "samples": len(poses),
        "max_xyz_spread_mm": float(np.max(np.linalg.norm(xyz - center[0], axis=1)) * 1000),
        "max_rotation_spread_deg": float(np.degrees((center[1].inv() * rotations).magnitude().max())),
    }


def measure_tags(frames, calibration, detector, base_from_camera):
    camera = calibration["camera"]
    matrix = np.asarray(camera["matrix"])
    distortion = np.asarray(camera["distortion"])
    sizes_mm = yaml.safe_load((ROOT / "config/apriltag_sizes.yaml").read_text())["black_edge_mm"]
    hits = {i: [] for i in TAG_IDS}
    best_image = None
    best_score = (0, -np.inf)
    for stamp, jpeg in frames:
        gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != (camera["height"], camera["width"]):
            raise ValueError("GoPro 해상도가 기존 hand–eye 보정과 다릅니다.")
        corners, ids, _ = detector(gray)
        found = {}
        for tag_id, corners_px in zip([] if ids is None else ids.ravel(), corners):
            if tag_id not in hits:
                continue
            result = solve_square(corners_px, matrix, distortion, edge=sizes_mm[int(tag_id)] / 1000)
            if result is None:
                continue
            rvec, xyz, error_px = result
            if tag_id not in found or error_px < found[tag_id][0]:
                found[tag_id] = error_px, (xyz, Rotation.from_rotvec(rvec))
        score = len(found), -sum(error for error, _ in found.values())
        if score > best_score:
            best_score = score
            best_image = stamp, jpeg
        for tag_id, (error, tag) in found.items():
            hits[tag_id].append((error, tag))
    result = {}
    for tag_id, samples in hits.items():
        if not samples:
            continue
        center, spread = summarize_poses([tag for _, tag in samples])
        result[str(tag_id)] = {
            "camera_from_tag": pose_list(center),
            "base_from_tag": pose_list(compose(base_from_camera, center)),
            "median_max_reprojection_px": float(np.median([error for error, _ in samples])),
            **spread,
        }
    return result, best_image


def capture_sample(robot, camera_reader, calibration, detector):
    first = pose(read_desk(robot))
    tcp = [first]
    frames = {}
    if camera_reader is not None:
        next_frame, clock_ns = camera_reader
        frame_after = clock_ns() + 1_000_000_000
    start = time.monotonic()
    next_pose = start + .15
    duration = 1.65 if camera_reader is not None else .45
    while time.monotonic() < start + duration:
        if camera_reader is None:
            time.sleep(.04)
        else:
            frame = next_frame(.06)
            if frame and frame[0] >= frame_after and len(frames) < 8:
                frames[frame[0]] = frame[1]
        if time.monotonic() >= next_pose:
            tcp.append(pose(read_desk(robot)))
            next_pose = time.monotonic() + .15
    tcp.append(pose(read_desk(robot)))
    translation = max(np.linalg.norm(np.asarray(p) - first[0]) for p, _ in tcp) * 1000
    rotation = max(rotation_distance_deg(first[1], r) for _, r in tcp)
    if translation > 1.0 or rotation > .5:
        raise ValueError(f"측정 중 TCP가 {translation:.2f} mm / {rotation:.2f}° 움직였습니다.")
    desk = pose_list(summarize_poses(tcp)[0])
    down_error = rotation_distance_deg(Rotation.from_quat(DOWN_DESK_XYZW), Rotation.from_quat(desk[3:]))
    policy_tcp = desk_to_policy_tcp(desk)
    sample = {
        "base_from_desk_tcp": desk,
        "base_from_policy_tcp": policy_tcp,
        "tcp_drift_mm": float(translation),
        "tcp_drift_deg": rotation,
        "down_error_deg": down_error,
        "camera_frames": len(frames),
        "tags": {},
    }
    image = None
    if frames:
        try:
            base_from_camera = compose(pose(policy_tcp), pose(calibration["tcp_from_gopro_optical"]))
            sample["tags"], image = measure_tags(frames.items(), calibration, detector, base_from_camera)
        except (ValueError, cv2.error) as exc:
            sample["camera_error"] = str(exc)
    return sample, image


def alignment(samples):
    result = {}
    touches = [pose(s["base_from_desk_tcp"]) for s in samples if s["kind"] == "touch"]
    if touches:
        center, spread = summarize_poses(touches)
        result["screw_center_base_m"] = center[0].tolist()
        result["touch_repeatability"] = spread
    for tag_id in TAG_IDS:
        key = str(tag_id)
        observed = [pose(s["tags"][key]["base_from_tag"]) for s in samples if key in s["tags"]]
        if observed:
            tag, spread = summarize_poses(observed)
            result[f"base_from_tag{tag_id}"] = pose_list(tag)
            result[f"tag{tag_id}_repeatability"] = spread
    if touches and "base_from_tag4" in result:
        error = (np.asarray(result["base_from_tag4"][:3]) - center[0]) * 1000
        result["tag4_minus_touch_xyz_mm"] = error.tolist()
        result["tag4_minus_touch_norm_mm"] = float(np.linalg.norm(error))
    if "base_from_tag5" in result:
        tag5 = pose(result["base_from_tag5"])
        x = tag5[1].as_matrix()[:, 0]
        result["tag5_yaw_deg_in_robot_base"] = float(np.degrees(np.arctan2(x[1], x[0])))
        if touches:
            fixture = center[0], tag5[1]
            result["base_from_screw_center_with_tag5_axes"] = pose_list(fixture)
            result["screw_center_in_tag5_m"] = inverse(tag5)[1].apply(center[0] - tag5[0]).tolist()
    return result


def open_camera(args, stack):
    if args.no_camera:
        return None, None, None
    try:
        calibration = json.loads(args.hand_eye.read_text())
        if importlib.util.find_spec("apriltag") is None:
            local = Path("/tmp/cs577-apriltag3-python-build")
            if local.is_dir():
                sys.path.insert(0, str(local))
        detector = make_detector("apriltag3")
        return stack.enter_context(camera_stream(args.gopro, args.existing_camera)), calibration, detector
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"GoPro 확인을 사용할 수 없습니다. TCP 접촉 좌표는 저장할 수 있습니다. ({exc})", flush=True)
        return None, None, None


def run(args):
    initial = read_desk(args.robot)
    down_error = rotation_distance_deg(Rotation.from_quat(DOWN_DESK_XYZW), Rotation.from_quat(initial[3:]))
    xyz_step = DRB_XYZ_STEP_M if args.speed_mm_s is None else np.full(3, args.speed_mm_s / (1000 * DRB_HZ))
    output = args.output or DEFAULT_OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "pose_order": ["x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"],
        "target_desk_xyzw": list(DOWN_DESK_XYZW),
        "initial_desk_xyzw": initial[3:],
        "initial_angle_from_down_deg": down_error,
        "alignment_speed_deg_s": ALIGN_SPEED_DEG_S,
        "command_hz": DRB_HZ,
        "full_deflection_xyz_step_mm": (xyz_step * 1000).tolist(),
        "hand_eye": None,
        "samples": [],
        "alignment": {},
    }
    path = output / "screw_touch_alignment.json"
    write_json(path, report)
    print(f"저장 폴더 {output}", flush=True)
    print(f"Desk 회전 목표 {list(DOWN_DESK_XYZW)} · 현재 차이 {down_error:.2f}°",
          flush=True)
    print(f"SpaceMouse XYZ 최대 증분 {(xyz_step * 1000).tolist()} mm · {DRB_HZ:g} Hz", flush=True)
    cv2.setNumThreads(1)
    with ExitStack() as stack:
        reader, calibration, detector = open_camera(args, stack)
        if reader is not None:
            report["hand_eye"] = str(args.hand_eye.resolve())
        teleop = LeftTeleop(args.robot, args.drb_root,
                           step=partial(fixed_orientation_step, xyz_step_m=xyz_step),
                           requires_button=False, command_period_s=1 / DRB_HZ, hold_on_release=True)
        stack.callback(teleop.close)
        print("SpaceMouse만 움직이면 XYZ 조종 · 왼쪽 버튼은 현재 위치에서 손목 방향 맞추기")
        print("나사 위 중심에 손끝이 닿으면 SpaceMouse에서 손을 떼고 Enter · 사진 확인 v · 종료 q")
        while True:
            try:
                key = input("> ").strip().lower()
            except EOFError:
                break
            if key == "q":
                break
            if key not in ("", "v"):
                continue
            if key == "v" and reader is None:
                print("GoPro 연결이 필요합니다.")
                continue
            teleop.check()
            try:
                with teleop.paused():
                    sample, image = capture_sample(args.robot, reader, calibration, detector)
            except (ValueError, OSError) as exc:
                print(f"{exc} 다시 측정하세요.", flush=True)
                continue
            sample["kind"] = "view" if key == "v" else "touch"
            if image is not None:
                sample["image_stamp_ns"], jpeg = image
                sample["image"] = f"{len(report['samples']) + 1:02d}_{sample['kind']}.jpg"
                (output / sample["image"]).write_bytes(jpeg)
            report["samples"].append(sample)
            report["alignment"] = alignment(report["samples"])
            write_json(path, report)
            print(f"저장 · TCP XYZ {np.round(sample['base_from_desk_tcp'][:3], 6).tolist()} m "
                  f"· 아래보기 차이 {sample['down_error_deg']:.2f}° · 태그 {', '.join(sample['tags']) or '미검출'}",
                  flush=True)
            if sample.get("camera_error"):
                print(sample["camera_error"], flush=True)
    print(json.dumps(report["alignment"], indent=2, ensure_ascii=False), flush=True)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", required=True, help="left Franka HTTP server base URL")
    parser.add_argument("--gopro", default="172.27.161.51")
    parser.add_argument("--existing-camera", action="store_true", help="reuse an active ROS GoPro stream")
    parser.add_argument("--no-camera", action="store_true")
    parser.add_argument("--hand-eye", type=Path, default=DEFAULT_HAND_EYE)
    parser.add_argument("--drb-root", type=Path, default=Path.home() / "drb_ws/IsaacSim-Hil-Serl")
    parser.add_argument("--speed-mm-s", type=float, help="override the DRB XYZ speeds with a single value")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.speed_mm_s is not None and not 0 < args.speed_mm_s <= DRB_XYZ_STEP_M.max() * DRB_HZ * 1000:
        parser.error("Use a positive speed up to 400 mm/s")
    try:
        run(args)
    except KeyboardInterrupt:
        return
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
