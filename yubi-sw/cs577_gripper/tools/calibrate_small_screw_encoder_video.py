"""Calibrate Small Screw ID 1 from archived GoPro video and robot encoder sweeps."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.align_small_screw_encoders import DATA  # noqa: E402
from tools.fit_small_screw_absolute_encoders import episode_frames, fit_robot_reference  # noqa: E402
from tools.gripper_control import AXES  # noqa: E402

VIDEO = ROOT / "reviews/jy/small_screw_JY"
REFERENCE = DATA / "encoder_check/absolute_reference_20261206T221154_KST"
RECORDED = DATA / "dataset"
ALIGNED = DATA / "dataset_encoder_aligned"
ABSOLUTE = DATA / "dataset_encoder_absolute"
PRIOR = DATA / "dataset_encoder_absolute_width_per_episode"
WIDTH_FEATURES = (1, 2, 7, 8)


def load_state_times(episode, baseline, meta):
    """Recover the original 30 Hz grid and verify it against the saved encoder rows."""
    from geometry_msgs.msg import PoseStamped
    from mcap.reader import make_reader
    from rclpy.serialization import deserialize_message
    from std_msgs.msg import String

    from cs577_gripper.export_lerobot import (
        BODY_TOPIC, PACKET_TOPICS, Capture, Sample, motor_sample, pico_sample, stamp_ns, synchronize,
    )
    from cs577_gripper.transforms import pose

    bag = ROOT / "data/small_screw_JY" / episode / "bag"
    packets = {stream: [] for stream in PACKET_TOPICS.values()}
    bodies = {}
    for path in sorted(bag.glob("*.mcap")):
        with path.open("rb") as stream:
            for _, channel, item in make_reader(stream, validate_crcs=True).iter_messages(
                    topics=[*PACKET_TOPICS, BODY_TOPIC]):
                if channel.topic == BODY_TOPIC:
                    message = deserialize_message(item.data, PoseStamped)
                    p, q = message.pose.position, message.pose.orientation
                    bodies[stamp_ns(message)] = pose([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
                else:
                    packet = json.loads(deserialize_message(item.data, String).data)
                    packets[PACKET_TOPICS[channel.topic]].append(packet)
    camera = packets["camera"]
    motor = packets["motor"]
    streams = (
        [Sample(p["pts_ns"], p["receive_ros_ns"], p["stream_id"], p["image_stamp_ns"]) for p in camera],
        [pico_sample(p, bodies, "pico_origin") for p in packets["pico"]],
        [motor_sample(p) for p in motor],
    )
    offsets = meta["offsets_ms"]
    timelines, runs, origin = synchronize(
        streams, Capture(bag, offsets["gopro_minus_pico"], offsets["gopro_minus_teensy"], "Small Screw"))
    if len(runs) != 1:
        raise ValueError(f"{episode}: expected one synchronized run")
    start, indices = runs[0]
    source = np.vstack([timelines[2].values[i] for i in indices[2]])
    if source.shape != baseline.shape or not np.allclose(source, baseline, atol=1e-6, rtol=1e-6):
        raise ValueError(f"{episode}: could not reconstruct the original encoder grid")
    review_origin = min(p["receive_ros_ns"] for p in camera + motor)
    return start + np.arange(len(source)) / meta["fps"] - (review_origin - origin) / 1e9


def width_columns(features, retained):
    edges = features[..., retained]
    return edges[..., 2:] - edges[..., :2]


def fit_delay(camera, motor, angles, width, predict, scale, nominal):
    candidates = np.unique(np.r_[np.arange(400, 1151, 5) / 1000, nominal])
    valid = (camera - candidates[-1] >= motor[0]) & (camera - candidates[0] <= motor[-1])
    frames = camera[valid]
    query = frames[None, :] - candidates[:, None]
    angles_at_frame = np.stack([np.interp(query, motor, axis) for axis in angles.T], axis=-1)
    residuals = (predict(angles_at_frame) - width[valid]) / scale
    blocks = np.floor(frames / .45).astype(int) % 3
    old = np.argmin(np.abs(candidates - nominal))
    fold_estimates = []
    scores = []
    for label in range(3):
        test = blocks == label
        train = residuals[:, ~test]
        bias = np.nanmedian(train, axis=1, keepdims=True)
        losses = np.log1p((train - bias) ** 2)
        best = np.nanmean(losses, axis=(1, 2)).argmin()
        fold_estimates.append(candidates[best])
        heldout = np.nanmean(np.log1p((residuals[:, test] - bias) ** 2), axis=(1, 2))
        scores.append([heldout[old], heldout[best]])
    bias = np.nanmedian(residuals, axis=1, keepdims=True)
    best = candidates[np.nanmean(np.log1p((residuals - bias) ** 2), axis=(1, 2)).argmin()]
    before, after = np.mean(scores, axis=0)
    applied = best if np.ptp(fold_estimates) <= .015 and before - after > .02 else nominal
    return applied, {"estimated_ms": float(best * 1000), "applied_ms": float(applied * 1000),
                     "fold_ms": (np.array(fold_estimates) * 1000).tolist(),
                     "blocked_loss_nominal": float(before), "blocked_loss_fitted": float(after)}


def correct_width(angles, anchor, params):
    return anchor + (angles - anchor) * params[1] + params[0]


def fit_width(time, measured, angles, anchor, predict, scale):
    blocks = np.floor(time / .5).astype(int) % 4
    identity = (0., 1.)

    def error(params):
        corrected = angles.copy()
        corrected[:, 0] = correct_width(corrected[:, 0], anchor, params)
        return predict(corrected) - measured

    def fit(train, free_gain):
        mask = np.isfinite(measured) & train[:, None]
        if free_gain:
            result = least_squares(lambda p: (error(p) / scale)[mask], identity,
                                   bounds=([-40., .65], [35., 1.35]), loss="soft_l1")
            return result.x
        result = least_squares(lambda p: (error((p[0], 1.)) / scale)[mask], [0.],
                               bounds=([-40.], [35.]), loss="soft_l1")
        return np.r_[result.x, 1.]

    def score(params, test):
        return float(np.nanmedian(np.abs(error(params)[test])))

    # Three groups of time blocks choose the model. The fourth checks the chosen
    # fit using frames that neither estimated the correction nor selected its form.
    calibration = blocks != 3
    trials = []
    for label in (0, 1, 2):
        validation = blocks == label
        train = calibration & ~validation
        trials.append([score(p, validation) for p in (identity, fit(train, False), fit(train, True))])
    losses = np.mean(trials, axis=0)
    best = int(np.argmin(losses))
    if best == 2 and losses[1] - losses[2] < .5:
        best = 1
    if losses[0] - losses[best] < max(.75, .07 * losses[0]):
        best = 0
    fitted = fit(calibration, best == 2) if best else identity
    audit = [score(p, ~calibration) for p in (identity, fitted)]
    if audit[1] >= audit[0]:
        best = 0
    params = fit(np.ones(len(time), dtype=bool), best == 2) if best else identity
    return params, {"form": ("unchanged", "offset", "offset_and_gain")[best],
                    "validation_width_error_px": dict(zip(("identity", "offset", "offset_and_gain"), losses.tolist())),
                    "audit_width_error_px": [audit[0], audit[1] if best else audit[0]]}


def calibrate(output, jobs):
    if output.exists():
        raise FileExistsError(output)
    cv2.setNumThreads(1)
    meta = json.loads((PRIOR / "dataset.json").read_text())
    base_meta = json.loads((RECORDED / "dataset.json").read_text())
    nominal = base_meta["offsets_ms"]["gopro_minus_teensy"] / 1000
    width_cal = meta["width_calibration"]
    anchor = width_cal["grasp_motor_deg"]
    prior_offsets = {r["episode"]: r["offset_deg"] for r in width_cal["per_episode"]}
    initials = {r["episode"]: np.array(r["initial_deg"])
                for r in json.loads((ABSOLUTE / "alignment.json").read_text())["episodes"]}
    counts = {r["episode"]: np.array(r["reference_teensy_counts"])
              for r in json.loads((ALIGNED / "alignment.json").read_text())["episodes"]}
    mapper = meta["gripper_observation"]
    directions = np.asarray(mapper["teensy_to_motor_direction"])
    degrees_per_count = 360 / mapper["counts_per_teensy_revolution"]
    predict_features, robot_mask, weights, robot_validation = fit_robot_reference(REFERENCE)
    validation_indices = np.flatnonzero(np.isin(np.flatnonzero(robot_mask), WIDTH_FEATURES))
    if len(validation_indices) != len(WIDTH_FEATURES):
        raise ValueError("Robot reference lacks both inner edges at the two width bands")
    width_scale = np.hypot(weights[validation_indices[:2]], weights[validation_indices[2:]])

    def predict(angles):
        return width_columns(predict_features(angles), validation_indices)

    with np.load(PRIOR / "episodes.npz", allow_pickle=False) as prior:
        arrays = {key: prior[key] for key in prior.files}
    with np.load(RECORDED / "episodes.npz", allow_pickle=False) as raw:
        states = {key: raw[key][:, 7:] for key in arrays if key.endswith("/state")}

    def calibrate_episode(key):
        episode = key.split("/")[0]
        features, camera, raw_counts, motor = episode_frames(VIDEO / episode)
        state_time = load_state_times(episode, states[key], base_meta)
        observed = width_columns(features, WIDTH_FEATURES)
        q = (raw_counts - counts[episode]) * directions * degrees_per_count + initials[episode]
        q[:, 0] += prior_offsets[episode]
        delay, timing = fit_delay(camera, motor, q, observed, predict, width_scale, nominal)
        physical_time = camera - delay
        mask = (physical_time >= motor[0]) & (physical_time <= motor[-1])
        at_frame = np.stack([np.interp(physical_time[mask], motor, axis) for axis in q.T], axis=-1)
        params, report = fit_width(physical_time[mask], observed[mask], at_frame, anchor, predict, width_scale)
        state = arrays[key].copy()
        previous = np.degrees(state[:, 7].astype(np.float64))
        # Adjust the width only. All other state and tag columns keep their saved sampling.
        old_sample = np.interp(state_time, motor, q[:, 0])
        new_sample = np.interp(state_time + nominal - delay, motor, q[:, 0])
        corrected = correct_width(previous + new_sample - old_sample, anchor, params)
        axis = AXES[1]
        bounded = np.clip(corrected, axis.low, axis.high)
        state[:, 7] = np.deg2rad(bounded)
        print(f"{episode} · {delay*1000:.0f} ms · {report['form']} · {params[0]:+.1f}° × {params[1]:.2f}", flush=True)
        return key, state, {**report, "episode": episode, "timing": timing,
                            "offset_deg": float(params[0]), "gain": float(params[1]),
                            "clipped_rows": int(np.count_nonzero(corrected != bounded)),
                            "width_delta_deg": [float(np.min(bounded - previous)), float(np.max(bounded - previous))]}

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(calibrate_episode, sorted(states)))
    for key, value, _ in results:
        arrays[key] = value
    report = {"source": str(PRIOR), "motor_id": 1, "anchor_deg": anchor, "camera_reference": str(REFERENCE),
              "robot_reference_validation": robot_validation,
              "method": "Compare archived GoPro jaw widths to the archived robot sweep; use blocked validation",
              "episodes": [row for _, _, row in results]}
    meta["gripper_observation"]["deployment_verified"] = False
    meta["encoder_video_calibration"] = {"motor_id": 1, "report": "encoder_video_calibration.json"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        np.savez_compressed(stage / "episodes.npz", **arrays)
        (stage / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n")
        (stage / "encoder_video_calibration.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    calibrate(args.output, args.jobs)


if __name__ == "__main__":
    main()
