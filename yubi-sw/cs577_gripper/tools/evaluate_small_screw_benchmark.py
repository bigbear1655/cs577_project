"""Compare held-out Small Screw action predictions and offline trajectory rollouts."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.proprioception import append_proprio_velocities  # noqa: E402
from tools.gripper_control import AXES  # noqa: E402
from tools.replay_small_screw_arm import MAX_DEG_S, MAX_MM_S  # noqa: E402
from tools.run_small_screw_policy import load_policy  # noqa: E402
from tools.train_small_screw_benchmark import DEFAULT_DATASET, DEFAULT_OUTPUT, EXAMPLES, SOURCES  # noqa: E402
from tools.train_small_screw_policy import load_splits, metrics, relative_pose  # noqa: E402

MODELS = ("diffusion", "act", "bc", "bc_gmm", "knn", "template")
PERIOD_S = .1
HORIZON = 8
REPLAN_STEPS = 3
MOTOR_LOW = np.deg2rad([axis.low for axis in AXES.values()])
MOTOR_HIGH = np.deg2rad([axis.high for axis in AXES.values()])
MAX_MOTOR_STEP_RAD = np.deg2rad(100 * 6 * PERIOD_S)


def save_knn_checkpoint(folder, dataset, train_features, train_actions, mean, scale):
    import torch

    meta = json.loads(dataset.with_name("dataset.json").read_text())
    horizon, action_dim = train_actions.shape[1:]
    payload = {
        "architecture": "knn",
        "model_config": {"global_cond_dim": train_features.shape[1], "input_dim": action_dim,
                         "horizon": horizon, "n_neighbors": 5},
        "layout": {"tag_ids": [], "gripper_observation": meta["gripper_observation"],
                   "observation_indices_at_30hz": [-6, -3, 0], "action_indices_at_30hz": list(range(3, 25, 3)),
                   "velocity_features": ["tcp_linear_m_s", "tcp_angular_rad_s", "motor_angular_rad_s"],
                   "velocity_intervals_at_30hz": [[-6, -3], [-3, 0]]},
        "normalizer": {"obs_mean": torch.from_numpy(mean), "obs_scale": torch.from_numpy(scale),
                       "action_center": torch.zeros(action_dim), "action_scale": torch.ones(action_dim)},
        "state_dict": {"features": torch.from_numpy(train_features), "actions": torch.from_numpy(train_actions)},
    }
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / "policy.tmp"
    torch.save(payload, temporary)
    temporary.replace(folder / "policy.pt")


def feature_row(states):
    return np.c_[relative_pose(states[None], states[-1:])[0], states[:, 7:]].reshape(30).astype(np.float32)


def relative_actions(future, anchor):
    return np.c_[relative_pose(future[None], anchor[None])[0], future[:, 7:] - anchor[7:]]


def advance(previous, anchor, action):
    rotation = Rotation.from_quat(anchor[3:7])
    target_xyz = anchor[:3] + rotation.apply(action[:3])
    offset = target_xyz - previous[:3]
    max_xyz = MAX_MM_S * PERIOD_S / 1000
    xyz = previous[:3] + offset / max(1., np.linalg.norm(offset) / max_xyz)
    previous_rotation = Rotation.from_quat(previous[3:7])
    target_rotation = rotation * Rotation.from_rotvec(action[3:6])
    rotation_delta = (previous_rotation.inv() * target_rotation).as_rotvec()
    max_rot = np.deg2rad(MAX_DEG_S * PERIOD_S)
    quat = (previous_rotation * Rotation.from_rotvec(
        rotation_delta / max(1., np.linalg.norm(rotation_delta) / max_rot))).as_quat()
    motor_delta = np.clip(anchor[7:] + action[6:], MOTOR_LOW, MOTOR_HIGH) - previous[7:]
    motors = previous[7:] + np.clip(motor_delta, -MAX_MOTOR_STEP_RAD, MAX_MOTOR_STEP_RAD)
    return np.r_[xyz, quat, motors]


def rollout(reference, predict, *, replan_steps=REPLAN_STEPS, manual_arm=False):
    # Two observed time intervals seed the input history as they do at deployment.
    trace = np.empty_like(reference)
    trace[:3] = reference[:3]
    for index in range(2, len(reference) - 1, replan_steps):
        anchor = trace[index]
        plan = predict(feature_row(trace[index-2:index+1]), index, anchor)
        if plan.shape != (HORIZON, 10) or not np.isfinite(plan).all():
            raise ValueError("Expected a finite 8-by-10 action chunk")
        for step, action in enumerate(plan[:min(replan_steps, len(reference)-1-index)]):
            target_index = index + step + 1
            trace[target_index] = advance(trace[target_index-1], anchor, action)
            if manual_arm:
                trace[target_index, :7] = reference[target_index, :7]
    return trace


def trace_metrics(reference, trace):
    reference, trace = reference[3:], trace[3:]
    orientation = Rotation.from_quat(reference[:, 3:7]).inv() * Rotation.from_quat(trace[:, 3:7])
    position = np.linalg.norm(reference[:, :3] - trace[:, :3], axis=1) * 1000
    motors = np.degrees(np.abs(reference[:, 7:] - trace[:, 7:]))
    return {"tcp_mm": float(position.mean()), "tcp_final_mm": float(position[-1]),
            "tcp_deg": float(np.degrees(orientation.magnitude()).mean()), "motor_deg": float(motors.mean()),
            "width_id1_deg": float(motors[:, 0].mean())}


def evaluate(args):
    splits = load_splits(args.dataset, EXAMPLES, validation_episodes=2, include_tags=False)
    train_x, train_y = (splits["train"][k] for k in ("x", "y"))
    val_x, val_y = (splits["validation"][k] for k in ("x", "y"))
    reports = {
        "replan_steps": args.replan,
        "data": {group: {"episodes": data["episodes"], "windows": len(data["x"])} for group, data in splits.items()},
    }
    with np.load(args.dataset, allow_pickle=False) as archive:
        states = {key.split("/", 1)[0]: archive[key][::3].astype(float)
                  for key in sorted(archive.files) if key.endswith("/state")}
    prediction = None
    if args.model in ("knn", "template"):
        from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors

        mean = train_x.mean(axis=0)
        scale = np.maximum(train_x.std(axis=0), .01)

        def normalize(pure_features):
            features = append_proprio_velocities(pure_features.reshape(-1, 3, 10), PERIOD_S)
            return np.clip((features.astype(np.float32) - mean) / scale, -12, 12)

        if args.model == "knn":
            x = np.clip((train_x - mean) / scale, -12, 12)
            regressor = KNeighborsRegressor(n_neighbors=5, weights="distance").fit(x, train_y.reshape(len(x), -1))
            if args.replan == REPLAN_STEPS:
                save_knn_checkpoint(args.output / args.model, args.dataset, x, train_y, mean, scale)

            def predict(features):
                return regressor.predict(normalize(features)).reshape(-1, HORIZON, 10)

            def predictor_for(reference):
                return lambda features, _index, _anchor: predict(features)[0]

            prediction = predict(val_x[:, :30])
        else:
            library = [states[name] for name in splits["train"]["episodes"]]
            starts = np.stack([feature_row(sequence[:3]) for sequence in library])
            neighbors = NearestNeighbors(n_neighbors=1).fit(normalize(starts))

            def predictor_for(reference):
                closest = int(neighbors.kneighbors(normalize(feature_row(reference[:3])), return_distance=False)[0, 0])
                sequence = library[closest].copy()
                source_rotation = Rotation.from_quat(sequence[:, 3:7])
                alignment = Rotation.from_quat(reference[2, 3:7]) * source_rotation[2].inv()
                sequence[:, :3] = reference[2, :3] + alignment.apply(sequence[:, :3] - sequence[2, :3])
                sequence[:, 3:7] = (alignment * source_rotation).as_quat()

                def predict(_, index, anchor):
                    future = np.minimum(np.arange(index+1, index+HORIZON+1), len(sequence)-1)
                    return relative_actions(sequence[future], anchor)

                return predict
    else:
        source = args.sources / "diffusion_policy"
        predict, tag_age = load_policy(args.output / args.model / "policy.pt", source, args.device, action_steps=HORIZON)
        if tag_age is not None:
            raise ValueError("This benchmark needs a proprioceptive checkpoint")

        def predictor_for(reference):
            return lambda features, _index, _anchor: predict(features)

        prediction = predict(val_x[:, :30])
        checkout = args.sources / {"diffusion": "diffusion_policy", "act": "lerobot",
                                  "bc": "robomimic", "bc_gmm": "robomimic"}[args.model]
        reports["source_revision"] = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if prediction is not None:
        reports["one_shot"] = metrics(val_y, prediction)

    by_episode, trajectories = {}, {}
    for episode in splits["validation"]["episodes"]:
        reference = states[episode]
        predict_episode = predictor_for(reference)
        full = rollout(reference, predict_episode, replan_steps=args.replan)
        hand = rollout(reference, predict_episode, replan_steps=args.replan, manual_arm=True)
        by_episode[episode] = {"full": trace_metrics(reference, full), "manual_arm": trace_metrics(reference, hand)}
        trajectories.update({f"{episode}/{key}": values for key, values in (
            ("demo", reference), ("full", full), ("manual_arm", hand),
        )})
    reports["episodes"] = by_episode
    for mode in ("full", "manual_arm"):
        keys = next(iter(by_episode.values()))[mode]
        reports[mode] = {key: float(np.mean([group[mode][key] for group in by_episode.values()])) for key in keys}
    folder = args.output / args.model
    folder.mkdir(parents=True, exist_ok=True)
    mode_suffix = "" if args.replan == REPLAN_STEPS else f"_replan{args.replan}"
    (folder / f"evaluation{mode_suffix}.json").write_text(json.dumps(reports, indent=2) + "\n")
    np.savez_compressed(folder / f"trajectories{mode_suffix}.npz", **trajectories)
    print(json.dumps({key: reports[key] for key in ("one_shot", "full", "manual_arm") if key in reports}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--replan", type=int, choices=range(1, HORIZON + 1), default=REPLAN_STEPS)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    evaluate(args)


if __name__ == "__main__":
    main()
