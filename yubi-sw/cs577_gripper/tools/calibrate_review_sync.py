"""Estimate GoPro/PICO timing from stationary AprilTags for two review examples.

Uses original JPEGs, calibrated fisheye intrinsics, and recorded body orientations.
Only writes review sidecars under reviews/jy/sync_check; never modifies source bags
or training configuration. Camera/encoder offsets are independently measured.

source /opt/ros/humble/setup.bash
python3 tools/calibrate_review_sync.py
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation, Slerp
import yaml

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ("big", "big_screw_JY", "20261203T125913Z-e47a13f0", [3], 765),
    ("small", "small_screw_JY", "20261203T132956Z-76881265", [3, 5], 735),
]
SQUARE = np.array([[-.5, .5, 0], [.5, .5, 0], [.5, -.5, 0], [-.5, -.5, 0]], dtype=np.float64)


def extract(group, episode, tags, output, force):
    """Preserve the same host time origin used by review_jy.py."""
    from mcap.reader import make_reader
    from rclpy.serialization import deserialize_message
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String

    sys.path.insert(0, str(ROOT))
    from cs577_gripper.export_lerobot import Sample, fit_clock

    files = sorted((ROOT / "data" / group / episode / "bag").glob("*.mcap"))
    fingerprint = json.dumps([[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in files])
    cache = output / f"{group}_vr_tags.npz"
    if cache.exists() and not force:
        with np.load(cache) as saved:
            if "fingerprint" in saved and str(saved["fingerprint"]) == fingerprint:
                return {k: saved[k] for k in saved.files}
    if not files:
        raise ValueError(f"No source MCAP: {group}/{episode}")
    packets = {k: [] for k in ("pico", "motor", "camera")}
    bodies, images = {}, {}
    topics = ["/cs577/pico/sample", "/cs577/motor/sample", "/cs577/gripper/body_pose",
              "/cs577/camera/frame_timing", "/cs577/camera/image_raw/compressed"]
    for path in files:
        with path.open("rb") as stream:
            for _, channel, message in make_reader(stream, validate_crcs=True).iter_messages(topics=topics):
                if channel.topic.endswith("compressed"):
                    msg = deserialize_message(message.data, CompressedImage)
                    stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
                    if stamp in images:
                        raise ValueError("Duplicate camera image stamp")
                    images[stamp] = bytes(msg.data)
                elif channel.topic.endswith("body_pose"):
                    msg = deserialize_message(message.data, PoseStamped)
                    p, q = msg.pose.position, msg.pose.orientation
                    bodies[msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec] = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
                else:
                    key = "camera" if channel.topic.endswith("frame_timing") else channel.topic.split("/")[-2]
                    packets[key].append(json.loads(deserialize_message(message.data, String).data))
    if any(not stream for stream in packets.values()):
        raise ValueError("Missing source stream")
    if len({p["origin_id"] for p in packets["pico"]}) != 1 or not all(p["tracked"] for p in packets["pico"]):
        raise ValueError("PICO origin changed or tracking was lost; split the recording first")
    if len({p["stream_id"] for p in packets["camera"]}) != 1:
        raise ValueError("Camera clock changed; split the recording first")
    origin = min(p["receive_ros_ns"] for k in ("motor", "camera") for p in packets[k])
    pico = sorted({p["source_ns"]: p for p in packets["pico"]}.values(), key=lambda p: p["source_ns"])
    camera = sorted(packets["camera"], key=lambda p: p["pts_ns"])
    if len(camera) != len(images) or {p["image_stamp_ns"] for p in camera} != images.keys():
        raise ValueError("Camera frame pairing mismatch")
    pt = fit_clock([Sample(p["source_ns"], p["receive_ros_ns"], p["origin_id"], None) for p in pico], origin)
    ct = fit_clock([Sample(p["pts_ns"], p["receive_ros_ns"], p["stream_id"], None) for p in camera], origin)
    if np.max(np.diff(pt)) > .067:
        raise ValueError("PICO gaps are too large to interpolate safely")
    poses = np.array([bodies[p["receive_ros_ns"]] for p in pico])
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    params = cv2.aruco.DetectorParameters() if hasattr(cv2.aruco, "ArucoDetector") else cv2.aruco.DetectorParameters_create()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.adaptiveThreshWinSizeMax = 53
    if hasattr(cv2.aruco, "ArucoDetector"):
        detect = cv2.aruco.ArucoDetector(dictionary, params).detectMarkers
    else:
        detect = lambda frame: cv2.aruco.detectMarkers(frame, dictionary, parameters=params)
    corners = {tag: [] for tag in tags}
    for packet in camera:
        frame = cv2.imdecode(np.frombuffer(images[packet["image_stamp_ns"]], np.uint8), cv2.IMREAD_GRAYSCALE)
        found, ids, _ = detect(frame)
        mapping = {} if ids is None else {int(tag): c.reshape(4, 2) for tag, c in zip(ids.ravel(), found)}
        for tag in tags:
            corners[tag].append(mapping.get(tag, np.full((4, 2), np.nan)))
    result = dict(pico_time=pt, poses=poses, camera_time=ct, fingerprint=np.array(fingerprint),
                  **{f"tag{tag}": np.array(points) for tag, points in corners.items()})
    np.savez(cache, **result)
    return result


def visual_rotations(times, corners, camera_matrix, distortion):
    valid_times, quaternions = [], []
    for time, points in zip(times, corners):
        if not np.isfinite(points).all():
            continue
        normal = cv2.fisheye.undistortPoints(points.reshape(-1, 1, 2), camera_matrix, distortion)
        ok, rotation, translation = cv2.solvePnP(SQUARE, normal, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok and translation[2, 0] > 0:
            valid_times.append(time)
            # PnP returns camera_from_tag; invert to get a camera orientation in
            # the stationary tag frame. Tag size does not affect orientation.
            quaternions.append(Rotation.from_rotvec(rotation.ravel()).inv().as_quat())
    if len(valid_times) < 20:
        raise ValueError("Too few stationary-tag poses")
    return np.array(valid_times), Rotation.from_quat(quaternions)


def rotation_pairs(times, rotations):
    pairs, vectors = [], []
    for i, time in enumerate(times):
        j = np.searchsorted(times, time + .18)
        if j == len(times) or times[j] - time > .25:
            continue
        # A ~0.2 s window reduces pose noise from small tags. Both streams use
        # exactly the same endpoints when fitting the relative rotations.
        pairs.append([time, times[j]])
        vectors.append((rotations[i].inv() * rotations[j]).as_rotvec())
    return np.array(pairs), np.array(vectors)


def calibrate(raw, tags, camera_matrix, distortion):
    pt = raw["pico_time"]
    vr = Slerp(pt, Rotation.from_quat(raw["poses"][:, 3:]))
    all_pairs, all_vectors, tag_ids, traces, detection_counts = [], [], [], [], {}
    for tag in tags:
        times, rotations = visual_rotations(raw["camera_time"], raw[f"tag{tag}"], camera_matrix, distortion)
        detection_counts[str(tag)] = len(times)
        pairs, vectors = rotation_pairs(times, rotations)
        traces.append({"tag": tag, "time": np.round(pairs.mean(axis=1), 6).tolist(),
                       "speed_deg_s": np.round(np.degrees(np.linalg.norm(vectors, axis=1)) / np.diff(pairs, axis=1).ravel(), 4).tolist()})
        # Use the same frame pairs for every candidate delay, avoiding a bias
        # from varying overlap near the beginning/end of the recording.
        valid = (pairs[:, 0] >= pt[0] + 1.5) & (pairs[:, 1] <= pt[-1] - .2)
        all_pairs.extend(pairs[valid]); all_vectors.extend(vectors[valid]); tag_ids.extend([tag] * int(valid.sum()))
    pairs, vectors, tag_ids = np.array(all_pairs), np.array(all_vectors), np.array(tag_ids)
    if len(pairs) < 40:
        raise ValueError("Too few rotation pairs across the delay-search interval")

    def score(delay, mask, alignment=None):
        motion = (vr(pairs[mask, 0] - delay).inv() * vr(pairs[mask, 1] - delay)).as_rotvec()
        if alignment is None:
            alignment, _ = Rotation.align_vectors(vectors[mask], motion)
        residual = vectors[mask] - alignment.apply(motion)
        return float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))), alignment

    grid = np.arange(-.2, 1.501, .01)

    def fit(mask):
        costs = np.array([score(delay, mask)[0] for delay in grid])
        winner = int(np.argmin(costs))
        if winner in (0, len(grid) - 1):
            raise ValueError("Delay optimum lies at the search boundary")
        result = minimize_scalar(lambda delay: score(delay, mask)[0], method="bounded",
                                 bounds=(max(grid[0], grid[winner] - .02), min(grid[-1], grid[winner] + .02)))
        return float(result.x), costs

    full = np.ones(len(pairs), dtype=bool)
    best, costs = fit(full)
    middle = np.median(pairs.mean(axis=1))
    early = pairs.mean(axis=1) < middle
    checks = {}
    for name, mask in [("early", early), ("late", ~early)] + [(f"tag{tag}", tag_ids == tag) for tag in tags]:
        delay, _ = fit(mask)
        error, alignment = score(delay, mask)
        result = {"delay_ms": round(delay * 1000, 2), "pairs": int(mask.sum()), "fit_rotation_rmse_deg": float(np.degrees(error))}
        if (~mask).any():
            result.update(heldout_before_deg=float(np.degrees(score(0, ~mask, alignment)[0])),
                          heldout_after_deg=float(np.degrees(score(delay, ~mask, alignment)[0])))
        checks[name] = result
    # Validate temporal consistency before presenting a candidate as a preview.
    if abs(checks["early"]["delay_ms"] - checks["late"]["delay_ms"]) > 70:
        raise ValueError("Early/late delay estimates disagree by more than 70 ms")
    if any(v.get("heldout_after_deg", 0) >= v.get("heldout_before_deg", float("inf")) for v in checks.values()):
        raise ValueError("Correction did not improve a held-out comparison")
    center_time = np.arange(pt[0] + .1, pt[-1] - .1, 1 / 90)
    speed = np.degrees((vr(np.clip(center_time - .1, pt[0], pt[-1])).inv()
                        * vr(np.clip(center_time + .1, pt[0], pt[-1]))).magnitude()) / .2
    motion = (vr(pairs[:, 0] - best).inv() * vr(pairs[:, 1] - best)).as_rotvec()
    correlation = float(np.corrcoef(np.linalg.norm(motion, axis=1), np.linalg.norm(vectors, axis=1))[0, 1])
    return {"estimated_gopro_minus_pico_ms": round(best * 1000, 2),
            "preview_gopro_minus_pico_ms": int(round(best * 1000 / 5) * 5),
            "rotation_rmse_before_deg": float(np.degrees(score(0, full)[0])),
            "rotation_rmse_after_deg": float(np.degrees(score(best, full)[0])),
            "speed_correlation": correlation, "detected_frames": detection_counts,
            "camera_frames": len(raw["camera_time"]), "checks": checks,
            "candidate_delay_ms": np.round(grid * 1000, 2).tolist(),
            "candidate_rotation_rmse_deg": np.degrees(costs).tolist(),
            "pico_time": np.round(pt, 6).tolist(), "poses": raw["poses"].tolist(),
            "vr_speed_time": np.round(center_time, 6).tolist(), "vr_speed_deg_s": np.round(speed, 4).tolist(),
            "tag_speed": traces,
            "method": "Fisheye-corrected stationary tag PnP; fit a shared delay and constant rotation between camera/PICO axes using ~0.2 s relative rotations. Verify held-out time halves and separate tags. No CAD camera mounting transform is required.",
            "limitation": "Two representative episodes only. One video frame is about 33 ms; fit values are not millisecond-precision guarantees. Rotation speeds are window averages; camera and VR windows are matched during fitting."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-detect source AprilTags")
    args = parser.parse_args()
    output = ROOT / "reviews/jy/sync_check"
    output.mkdir(parents=True, exist_ok=True)
    model = yaml.safe_load((ROOT / "config/gopro_intrinsics.yaml").read_text())["models"]["fisheye"]
    camera_matrix = np.array(model["camera_matrix"]["data"]).reshape(3, 3)
    distortion = np.array(model["distortion_coefficients"]["data"])
    summaries = []
    for key, group, episode, tags, encoder_ms in CASES:
        raw = extract(group, episode, tags, output, args.force)
        report = calibrate(raw, tags, camera_matrix, distortion)
        report.update(group=group, episode=episode, tags=tags, gopro_minus_teensy_ms=encoder_ms)
        report["pico_shift_to_motor_ms"] = report["preview_gopro_minus_pico_ms"] - encoder_ms
        (output / f"{key}_vr_sync.json").write_text(json.dumps(report, separators=(",", ":")))
        summary = {k: v for k, v in report.items() if k not in ("pico_time", "poses", "vr_speed_time", "vr_speed_deg_s", "tag_speed", "candidate_delay_ms", "candidate_rotation_rmse_deg")}
        summaries.append(summary)
        print(json.dumps(summary, indent=2), flush=True)
    (output / "three_source_summary.json").write_text(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
