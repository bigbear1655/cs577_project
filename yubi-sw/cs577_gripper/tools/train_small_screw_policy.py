"""Train an MLP imitation policy for the Small Screw arm and gripper."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.proprioception import append_proprio_velocities  # noqa: E402


HISTORY = np.array([-6, -3, 0])  # 0.2 s, 0.1 s, current
FUTURE = np.arange(3, 25, 3)  # targets every 0.1 s through 0.8 s
ACTION_DIM = 10  # relative TCP xyz, rotvec, and four pinion-angle changes


def relative_pose(states, anchor):
    current = Rotation.from_quat(anchor[:, 3:7]).inv()
    xyz = np.einsum("nij,ntj->nti", current.as_matrix(), states[:, :, :3] - anchor[:, None, :3])
    rotations = Rotation.from_quat(states[:, :, 3:7].reshape(-1, 4))
    relative = Rotation.from_quat(np.repeat(current.as_quat(), states.shape[1], axis=0)) * rotations
    return np.concatenate([xyz, relative.as_rotvec().reshape(*xyz.shape)], axis=-1)


def examples(tag, state, *, use_velocity=False):
    centers = np.arange(-HISTORY[0], len(state) - FUTURE[-1])
    previous = state[centers[:, None] + HISTORY]
    future = state[centers[:, None] + FUTURE]
    anchor = state[centers]
    features = [relative_pose(previous, anchor), previous[:, :, 7:]]
    if tag is not None:
        features.insert(0, tag[centers[:, None] + HISTORY])
    observations = np.concatenate(features, axis=-1)
    actions = np.concatenate([relative_pose(future, anchor), future[:, :, 7:] - anchor[:, None, 7:]], axis=-1)
    if use_velocity:
        return append_proprio_velocities(observations, (HISTORY[1] - HISTORY[0]) / 30), actions
    return observations.reshape(len(centers), -1), actions


def load_splits(path, make_examples=examples, *, validation_episodes=None, include_tags=True,
                minimum_rows=FUTURE[-1] - HISTORY[0] + 1):
    with np.load(path) as data:
        state_keys = sorted(key for key in data.files if key.endswith("/state"))
        episodes = sorted({key.split("/", 1)[0] for key in state_keys})
        if validation_episodes is None:
            names = ("train", "validation", "test")
            assignment = {
                episode: ("test" if i % 5 == 4 else "validation" if i % 5 == 2 else "train")
                for i, episode in enumerate(episodes)
            }
        else:
            if not 1 <= validation_episodes < len(episodes):
                raise ValueError("Validation episode count must leave at least one training episode")
            names = ("train", "validation")
            # Choose the midpoint of each equal-sized capture-order interval.
            validation_indices = {(2 * i + 1) * len(episodes) // (2 * validation_episodes)
                                  for i in range(validation_episodes)}
            assignment = {episode: "validation" if i in validation_indices else "train"
                          for i, episode in enumerate(episodes)}
        splits = {name: {"x": [], "y": [], "episodes": []} for name in names}
        for key in state_keys:
            episode = key.split("/", 1)[0]
            state = data[key]
            if len(state) < minimum_rows:
                continue
            tag = data[key[:-5] + "tags"] if include_tags else None
            x, y = make_examples(tag, state)
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"Non-finite feature or target in {key}")
            split = splits[assignment[episode]]
            split["x"].append(x)
            split["y"].append(y)
            split["episodes"].append(episode)
    for split in splits.values():
        if not split["x"]:
            raise ValueError("A dataset split has no valid training windows")
        split["x"] = np.concatenate(split["x"]).astype(np.float32)
        split["y"] = np.concatenate(split["y"]).astype(np.float32)
        split["episodes"] = sorted(set(split["episodes"]))
    if validation_episodes is not None and sum(len(split["episodes"]) for split in splits.values()) != len(episodes):
        raise ValueError("One or more demonstrations are too short to produce a window")
    return splits


def metrics(truth, prediction):
    xy = np.linalg.norm(truth[..., :3] - prediction[..., :3], axis=-1)
    shape = truth.shape[:2]
    actual = Rotation.from_rotvec(truth[..., 3:6].reshape(-1, 3))
    forecast = Rotation.from_rotvec(prediction[..., 3:6].reshape(-1, 3))
    rotation = (actual.inv() * forecast).magnitude().reshape(shape)
    motor = np.abs(truth[..., 6:] - prediction[..., 6:])
    return {
        "mean_tcp_pos_mm": float(xy.mean() * 1000),
        "mean_tcp_rot_deg": float(np.degrees(rotation.mean())),
        "mean_motor_rad": float(motor.mean()),
        "first_100ms_tcp_pos_mm": float(xy[:, 0].mean() * 1000),
        "first_100ms_tcp_rot_deg": float(np.degrees(rotation[:, 0].mean())),
        "first_100ms_motor_mean_rad": float(motor[:, 0].mean()),
    }


def build_mlp(global_cond_dim, input_dim, horizon):
    return nn.Sequential(
        nn.Linear(global_cond_dim, 128), nn.SiLU(),
        nn.Linear(128, 128), nn.SiLU(),
        nn.Linear(128, horizon * input_dim), nn.Unflatten(1, (horizon, input_dim)),
    )


def train(dataset, epochs, device, *, use_tags=True, use_velocity=False, validation_episodes=None):
    dataset_meta = json.loads(dataset.with_name("dataset.json").read_text())
    gripper = dataset_meta.get("gripper_observation", {})
    if not use_tags and (dataset_meta["fps"] != 30 or gripper.get("reference") != "dynamixel_absolute"
                         or gripper.get("motor_ids") != [1, 2, 3, 4] or gripper.get("joint_units") != "radians"):
        raise ValueError("The proprio-only MLP needs 30 Hz data and calibrated motor radians in ID order")
    if use_velocity and use_tags:
        raise ValueError("Velocity features require the proprio-only input layout")
    torch.manual_seed(577)
    torch.set_num_threads(2)
    split = load_splits(dataset, make_examples=partial(examples, use_velocity=use_velocity),
                        validation_episodes=validation_episodes, include_tags=use_tags)
    x_train, y_train = split["train"]["x"], split["train"]["y"]
    x_mean = x_train.mean(axis=0)
    x_scale = np.maximum(x_train.std(axis=0), .01)
    y_mean = y_train.mean(axis=0)
    y_scale = np.maximum(y_train.std(axis=0), .001)
    tensors = {}
    for name, group in split.items():
        tensors[name] = (
            torch.as_tensor(np.clip((group["x"] - x_mean) / x_scale, -12, 12), device=device),
            torch.as_tensor((group["y"] - y_mean) / y_scale, device=device),
        )
    model_config = {"global_cond_dim": x_train.shape[-1], "input_dim": ACTION_DIM, "horizon": len(FUTURE)}
    model = build_mlp(**model_config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    loss_fn = nn.SmoothL1Loss()
    x, y = tensors["train"]
    val_x, val_y = tensors["validation"]
    best_state = None
    best_loss = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for i in torch.randperm(len(x), device=device).split(128):
            loss = loss_fn(model(x[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(val_x), val_y).item()
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            history.append({"epoch": epoch, "validation_smooth_l1": val_loss})
            print(f"epoch={epoch} val={val_loss:.5f} best={best_loss:.5f}", flush=True)
    if best_state is None:
        raise ValueError("No finite validation result")
    model.load_state_dict(best_state)
    model.eval()
    evaluation = "test" if "test" in split else "validation"
    eval_x, _ = tensors[evaluation]
    with torch.no_grad():
        prediction = model(eval_x).cpu().numpy() * y_scale + y_mean
    if not np.isfinite(prediction).all():
        raise ValueError("MLP evaluation produced a non-finite action")
    truth = split[evaluation]["y"]
    observation_features = ["anchor_relative_tcp_pose", "absolute_logged_pinion_rad"]
    if use_tags:
        observation_features = ["tag5_pose_and_validity", "tag4_pose_and_validity", *observation_features]
    report = {
        "model": "tag and proprioception MLP behavior cloning" if use_tags else "proprioception-only MLP behavior cloning",
        "dataset": str(dataset),
        "action_layout": ["anchor_relative_tcp_xyz_m", "anchor_relative_tcp_rotvec_rad", "pinion_delta_rad"],
        "observation_features_per_step": observation_features,
        "history_steps_at_30hz": HISTORY.tolist(),
        "future_steps_at_30hz": FUTURE.tolist(),
        "input_size": x_train.shape[-1],
        "uses_velocity": use_velocity,
        "tag_pose_frame": dataset_meta["tag_pose_frame"] if use_tags else None,
        "tag_translation_units": dataset_meta["translation"] if use_tags else None,
        "splits": {name: {"episodes": group["episodes"], "windows": len(group["x"])}
                   for name, group in split.items()},
        "best_epoch": best_epoch,
        "validation_loss": best_loss,
        "history": history,
        f"{evaluation}_policy": metrics(truth, prediction),
        f"{evaluation}_hold_current_baseline": metrics(truth, np.zeros_like(truth)),
    }
    if use_tags:
        checkpoint = {"state_dict": best_state, "x_mean": torch.from_numpy(x_mean), "x_scale": torch.from_numpy(x_scale),
                      "y_mean": torch.from_numpy(y_mean), "y_scale": torch.from_numpy(y_scale), "layout": report}
    else:
        layout = {
            "tag_ids": [], "coordinate_anchor": "policy TCP at current observation",
            "observation_features_per_step": ["ee_relative_xyz_m", "ee_relative_rotvec_rad", gripper["feature"]],
            "action": ["relative_tcp_xyz_m", "relative_tcp_rotvec_rad", "encoder_delta_rad"],
            "observation_indices_at_30hz": HISTORY.tolist(), "action_indices_at_30hz": FUTURE.tolist(),
            "gripper_observation": gripper,
        }
        if use_velocity:
            layout["velocity_features"] = ["tcp_linear_m_s", "tcp_angular_rad_s", "motor_angular_rad_s"]
            layout["velocity_intervals_at_30hz"] = [[-6, -3], [-3, 0]]
        checkpoint = {
            "architecture": "mlp", "model_config": model_config, "epoch": best_epoch, "state_dict": best_state,
            "layout": layout,
            "normalizer": {key: torch.from_numpy(value) for key, value in (
                ("obs_mean", x_mean), ("obs_scale", x_scale), ("action_center", y_mean), ("action_scale", y_scale),
            )},
        }
        report["layout"] = layout
    return report, checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "reviews/jy/small_screw_policy_tcp_pilot")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-tag", action="store_true", help="Use only TCP history and motor angles")
    parser.add_argument("--velocity", action="store_true", help="Append two causal TCP and motor velocity intervals")
    parser.add_argument("--validation-episodes", type=int,
                        help="Hold out only this many episodes and train on all the rest")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.epochs < 1 or (args.validation_episodes is not None and args.validation_episodes < 1):
        parser.error("Epochs and validation episode count must be positive")
    if args.velocity and not args.no_tag:
        parser.error("--velocity requires --no-tag")
    dataset = args.dataset or (ROOT / "reviews/jy/small_screw_diffusion/dataset_encoder_absolute/episodes.npz"
                               if args.no_tag else args.directory / "episodes.npz")
    default_mlp = "small_screw_mlp_velocity" if args.velocity else "small_screw_mlp_proprio"
    output = args.output or (ROOT / "reviews/jy" / default_mlp if args.no_tag else args.directory)
    report, checkpoint = train(dataset, args.epochs, args.device,
                               use_tags=not args.no_tag, use_velocity=args.velocity,
                               validation_episodes=args.validation_episodes)
    output.mkdir(parents=True, exist_ok=True)
    pending = output / "policy.tmp"
    torch.save(checkpoint, pending)
    pending.replace(output / "policy.pt")
    rendered = json.dumps(report, indent=2)
    (output / "training.json").write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
