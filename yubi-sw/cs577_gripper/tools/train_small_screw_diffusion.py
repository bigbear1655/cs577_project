"""Train a state-only Small Screw Diffusion Policy, optionally excluding Tag 4."""

import argparse
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn.functional import mse_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs577_gripper.relative import rotation_to_vector, vector_to_rotation  # noqa: E402
from cs577_gripper.gripper_observation import ABSOLUTE_REFERENCE, MOTOR_IDS, OBSERVATION_REFERENCE  # noqa: E402
from cs577_gripper.proprioception import append_proprio_velocities  # noqa: E402
from tools.train_small_screw_policy import ACTION_DIM, FUTURE, HISTORY, load_splits, metrics, relative_pose  # noqa: E402


SCREW_TAG_ID = 4
TRAIN_NOISE_STEPS = 50
INFERENCE_STEPS = 16
SCHEDULER_CONFIG = {
    "num_train_timesteps": TRAIN_NOISE_STEPS,
    "beta_schedule": "squaredcos_cap_v2",
    "prediction_type": "epsilon",
    "clip_sample": True,
}


def screw_history_in_anchor(tags, states, past_rows, centers, fps, max_age):
    """Place observed screw poses in the current observation's TCP frame.

    During a short dropout, use the last observed pose with the EE pose from that
    same sample. This compensates for tool motion without inventing screw motion.
    """
    frame = np.arange(len(tags))
    direct = tags[:, 9] > 0.5
    last_seen = np.maximum.accumulate(np.where(direct, frame, -1))
    matched = last_seen[past_rows]
    ages = np.where(matched >= 0, (past_rows - matched) / fps, np.inf)
    usable = ages <= max_age
    result = np.zeros((*past_rows.shape, 11), dtype=np.float64)
    result[..., 9] = direct[past_rows]
    result[..., 10] = np.minimum(ages, max_age)
    if usable.any():
        source = matched[usable]
        current = np.broadcast_to(centers[:, None], past_rows.shape)[usable]
        source_rotation = Rotation.from_quat(states[source, 3:7])
        anchor_inverse = Rotation.from_quat(states[current, 3:7]).inv()
        world_from_tag_xyz = states[source, :3] + source_rotation.apply(tags[source, :3])
        world_from_tag_rotation = source_rotation * vector_to_rotation(tags[source, 3:9], "rot6d")
        result[usable, :3] = anchor_inverse.apply(world_from_tag_xyz - states[current, :3])
        result[usable, 3:9] = rotation_to_vector(anchor_inverse * world_from_tag_rotation, "rot6d")
    return result


def screw_examples(tags, states, *, tag_index, fps, max_age, future_steps=FUTURE, use_velocity=False):
    centers = np.arange(-HISTORY[0], len(states) - future_steps[-1])
    past_rows = centers[:, None] + HISTORY
    past = states[past_rows]
    future = states[centers[:, None] + future_steps]
    anchor = states[centers]
    features = [relative_pose(past, anchor), past[:, :, 7:]]
    if tag_index is not None:
        tag_features = tags[:, tag_index * 11:(tag_index + 1) * 11]
        features.insert(0, screw_history_in_anchor(tag_features, states, past_rows, centers, fps, max_age))
    observations = np.concatenate(features, axis=-1)
    actions = np.concatenate([relative_pose(future, anchor), future[:, :, 7:] - anchor[:, None, 7:]], axis=-1)
    if use_velocity:
        return append_proprio_velocities(observations, (HISTORY[1] - HISTORY[0]) / fps), actions
    return observations.reshape(len(centers), -1), actions


@torch.inference_mode()
def sample_actions(model, scheduler, observations, *, seed=577, batch_size=128, samples_per_observation=1,
                   horizon=len(FUTURE)):
    """Sample normalized action chunks with DDIM from normalized observations."""
    device = observations.device
    scheduler.set_timesteps(INFERENCE_STEPS, device=device)
    shape = (len(observations), horizon, ACTION_DIM)
    noise = torch.stack([
        torch.randn(shape, generator=torch.Generator(device=device).manual_seed(seed + i), device=device)
        for i in range(samples_per_observation)
    ], dim=1).flatten(0, 1)
    conditioning = observations.repeat_interleave(samples_per_observation, dim=0)
    predictions = []
    for inputs, sample in zip(conditioning.split(batch_size), noise.split(batch_size)):
        for timestep in scheduler.timesteps:
            eps = model(sample, timestep, global_cond=inputs)
            sample = scheduler.step(eps, timestep, sample, eta=0.0).prev_sample
        predictions.append(sample)
    return torch.cat(predictions).reshape(len(observations), samples_per_observation, *shape[1:]).mean(dim=1)


def evaluate_sampling(model, scheduler, tensors, splits, y_center, y_scale):
    val_x, val_y = tensors["validation"]
    horizon = val_y.shape[1]
    sampling = []
    for count in (1, 4):
        prediction = sample_actions(model, scheduler, val_x, samples_per_observation=count, horizon=horizon)
        actions = prediction.cpu().numpy() * y_scale + y_center
        if not np.isfinite(actions).all():
            raise ValueError("Validation inference produced a non-finite action")
        sampling.append({"samples": count, "validation_action_mse": mse_loss(prediction, val_y).item(),
                         **metrics(splits["validation"]["y"], actions)})
    best = min(sampling, key=lambda result: result["validation_action_mse"])
    report = {
        "num_action_samples": best["samples"],
        "validation_sampling": sampling,
    }
    if "test" not in splits:
        y = splits["validation"]["y"]
        report["validation_policy"] = {key: value for key, value in best.items()
                                       if key not in ("samples", "validation_action_mse")}
        report["validation_hold_current_baseline"] = metrics(y, np.zeros_like(y))
        return report
    test = splits["test"]
    actions = sample_actions(model, scheduler, tensors["test"][0], samples_per_observation=best["samples"],
                             horizon=horizon)
    predicted = actions.cpu().numpy() * y_scale + y_center
    if not np.isfinite(predicted).all():
        raise ValueError("Test inference produced a non-finite action")
    return {**report,
        "test_policy": metrics(test["y"], predicted),
        "test_hold_current_baseline": metrics(test["y"], np.zeros_like(test["y"])),
    }


def train(dataset, output, epochs, batch_size, device, *, use_tag=True, validation_episodes=None,
          horizon=len(FUTURE), use_velocity=False):
    from diffusers import DDIMScheduler
    from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
    from diffusion_policy.model.diffusion.ema_model import EMAModel

    meta = json.loads(dataset.with_name("dataset.json").read_text())
    if use_tag and (meta["tag_pose_frame"], meta["translation"], meta.get("tag_detector")) != ("tcp", "metres", "apriltag3"):
        raise ValueError("Expected an AprilTag 3 dataset with tag poses in the hand TCP, in metres")
    if meta["fps"] != 30:
        raise ValueError("This policy's history and action indices expect 30 Hz demonstrations")
    if use_velocity and use_tag:
        raise ValueError("Velocity features require the proprio-only input layout")
    gripper = meta.get("gripper_observation")
    if gripper is not None and (gripper["reference"] not in (OBSERVATION_REFERENCE, ABSOLUTE_REFERENCE)
                                or gripper["motor_ids"] != list(MOTOR_IDS) or gripper["joint_units"] != "radians"):
        raise ValueError("Gripper states must be in radians in Dynamixel ID order with a known reference")
    future_steps = 3 * np.arange(1, horizon + 1)
    build = partial(screw_examples, tag_index=meta["tag_ids"].index(SCREW_TAG_ID) if use_tag else None,
                    fps=meta["fps"], max_age=meta["max_tag_age_s"] if use_tag else None,
                    future_steps=future_steps, use_velocity=use_velocity)
    splits = load_splits(dataset, make_examples=build, validation_episodes=validation_episodes, include_tags=use_tag,
                         minimum_rows=future_steps[-1] - HISTORY[0] + 1)
    x_train, y_train = splits["train"]["x"], splits["train"]["y"]
    x_mean = x_train.mean(axis=0)
    x_scale = np.maximum(x_train.std(axis=0), 0.01)
    y_min = y_train.min(axis=(0, 1))
    y_max = y_train.max(axis=(0, 1))
    y_center = (y_max + y_min) / 2
    y_scale = np.maximum((y_max - y_min) / 2, 1e-5)

    device = torch.device(device)
    torch.manual_seed(577)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    tensors = {
        name: (
            torch.as_tensor(np.clip((group["x"] - x_mean) / x_scale, -12, 12), device=device),
            torch.as_tensor((group["y"] - y_center) / y_scale, device=device),
        )
        for name, group in splits.items()
    }
    normalizer = {name: torch.from_numpy(array) for name, array in (
        ("obs_mean", x_mean), ("obs_scale", x_scale), ("action_center", y_center), ("action_scale", y_scale),
    )}
    model_config = {
        "input_dim": ACTION_DIM, "global_cond_dim": x_train.shape[-1], "diffusion_step_embed_dim": 64,
        "down_dims": [64, 128], "kernel_size": 3, "n_groups": 8, "cond_predict_scale": True,
    }
    model = ConditionalUnet1D(**model_config).to(device)
    ema = EMAModel(deepcopy(model), power=0.75)
    scheduler = DDIMScheduler(**SCHEDULER_CONFIG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-6)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=3e-5)
    x, y = tensors["train"]
    val_x, val_y = tensors["validation"]
    val_indices = torch.linspace(0, len(val_x) - 1, min(512, len(val_x)), device=device).long()
    val_x, val_y = val_x[val_indices], val_y[val_indices]

    features = ["ee_relative_xyz_m", "ee_relative_rotvec_rad",
                gripper["feature"] if gripper else "encoder_angles_rad"]
    if use_tag:
        features = ["tag4_xyz_m", "tag4_rot6d", "tag4_detected", "tag4_age_s", *features]
    layout = {
        "tag_ids": [SCREW_TAG_ID] if use_tag else [],
        "coordinate_anchor": "policy TCP at current observation",
        "observation_features_per_step": features,
        "action": ["relative_tcp_xyz_m", "relative_tcp_rotvec_rad", "encoder_delta_rad"],
        "observation_indices_at_30hz": HISTORY.tolist(),
        "action_indices_at_30hz": future_steps.tolist(),
        "num_inference_steps": INFERENCE_STEPS,
    }
    if use_tag:
        layout["tag_max_age_s"] = meta["max_tag_age_s"]
    if use_velocity:
        layout["velocity_features"] = ["tcp_linear_m_s", "tcp_angular_rad_s", "motor_angular_rad_s"]
        layout["velocity_intervals_at_30hz"] = [[-6, -3], [-3, 0]]
    if gripper is not None:
        layout["gripper_observation"] = gripper
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "policy.pt"
    best_epoch, best_score = 0, float("inf")
    history = []
    split_report = {name: {"episodes": group["episodes"], "windows": len(group["x"])} for name, group in splits.items()}
    print("Windows:", {name: group["windows"] for name, group in split_report.items()}, flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = torch.zeros((), device=device)
        for indices in torch.randperm(len(x), device=device).split(batch_size):
            targets = y[indices]
            noise = torch.randn_like(targets)
            timesteps = torch.randint(TRAIN_NOISE_STEPS, (len(indices),), device=device)
            noisy = scheduler.add_noise(targets, noise, timesteps)
            prediction = model(noisy, timesteps, global_cond=x[indices])
            loss = mse_loss(prediction, noise)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            ema.step(model)
            epoch_loss += loss.detach() * len(indices)
        decay.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            sampled = sample_actions(ema.averaged_model, scheduler, val_x, horizon=horizon)
            score = mse_loss(sampled, val_y).item()
            entry = {"epoch": epoch, "train_noise_mse": (epoch_loss / len(x)).item(), "validation_action_mse": score}
            history.append(entry)
            if score < best_score:
                payload = {
                    "state_dict": {name: tensor.detach().cpu() for name, tensor in ema.averaged_model.state_dict().items()},
                    "model_config": model_config,
                    "scheduler_config": SCHEDULER_CONFIG,
                    "normalizer": normalizer,
                    "layout": layout,
                    "epoch": epoch,
                }
                temporary = checkpoint.with_suffix(".tmp")
                torch.save(payload, temporary)
                temporary.replace(checkpoint)
                best_epoch, best_score = epoch, score
            print(json.dumps({**entry, "best_epoch": best_epoch}), flush=True)

    if best_epoch == 0:
        raise RuntimeError("No finite validation checkpoint was produced")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    ema.averaged_model.load_state_dict(saved["state_dict"])
    sampling_report = evaluate_sampling(ema.averaged_model, scheduler, tensors, splits, y_center, y_scale)
    layout["num_action_samples"] = sampling_report["num_action_samples"]
    saved["layout"] = layout
    temporary = checkpoint.with_suffix(".tmp")
    torch.save(saved, temporary)
    temporary.replace(checkpoint)
    report = {
        "model": "conditional 1D U-Net diffusion policy (DDIM sampling, offline)",
        "device": str(device), "model_parameters": sum(p.numel() for p in model.parameters()),
        "dataset": str(dataset), "tag_detector": meta["tag_detector"] if use_tag else None,
        "sync_offsets_ms": meta["offsets_ms"],
        "sync_offset_scope": meta["offset_scope"], "layout": layout, "split": split_report,
        "best_epoch": best_epoch, "val_action_mse": best_score,
        **sampling_report,
        "history": history,
    }
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    evaluation = "test" if "test" in splits else "validation"
    print(json.dumps({k: report[k] for k in (
        "best_epoch", f"{evaluation}_policy", f"{evaluation}_hold_current_baseline",
    )}, indent=2))


def main():
    default_output = ROOT / "reviews/jy/small_screw_diffusion"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-tag", action="store_true", help="Use only the TCP history and motor angles")
    parser.add_argument("--velocity", action="store_true", help="Append two causal TCP and motor velocity intervals")
    parser.add_argument("--validation-episodes", type=int,
                        help="Hold out this many episodes for validation and train on all remaining episodes")
    parser.add_argument("--diffusion-policy-source", "--umi", type=Path,
                        default=ROOT.parents[1] / "policy_sources/diffusion_policy",
                        help="Checkout of https://github.com/real-stanford/diffusion_policy")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--horizon", type=int, default=len(FUTURE), help="Number of predicted 100 ms action steps")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if args.horizon < 2 or args.horizon % 2:
        parser.error("the U-Net requires an even horizon of at least two steps")
    if args.velocity and not args.no_tag:
        parser.error("--velocity requires --no-tag")
    if args.validation_episodes is not None and args.validation_episodes < 1:
        parser.error("validation episode count must be positive")
    source = args.diffusion_policy_source.resolve()
    if not (source / "diffusion_policy/model/diffusion/conditional_unet1d.py").is_file():
        parser.error(f"Diffusion Policy checkout not found at {source}")
    sys.path.insert(0, str(source))
    dataset = args.dataset or default_output / (
        "dataset_encoder_absolute/episodes.npz" if args.no_tag else "dataset/episodes.npz")
    output = args.output or (default_output / "policy_proprio_only" if args.no_tag else default_output)
    if args.output is None and (args.horizon != len(FUTURE) or args.velocity):
        name = "policy_tag4" if not args.no_tag else "policy_proprio_velocity" if args.velocity else "policy_proprio_only"
        output = default_output / f"{name}_h{args.horizon}"
    train(dataset, output, args.epochs, args.batch_size, args.device,
          use_tag=not args.no_tag, validation_episodes=args.validation_episodes, horizon=args.horizon,
          use_velocity=args.velocity)


if __name__ == "__main__":
    main()
