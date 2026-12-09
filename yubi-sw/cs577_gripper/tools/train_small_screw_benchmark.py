"""Train upstream ACT or robomimic policies on Small Screw action chunks."""

import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.small_screw_policy_backends import build_chunk_model  # noqa: E402
from tools.train_small_screw_diffusion import screw_examples  # noqa: E402
from tools.train_small_screw_policy import ACTION_DIM, FUTURE, HISTORY, load_splits, metrics  # noqa: E402

DEFAULT_REVIEW = ROOT / "reviews/jy/small_screw_diffusion"
DEFAULT_DATASET = DEFAULT_REVIEW / "dataset_encoder_absolute_100rpm/episodes.npz"
DEFAULT_OUTPUT = DEFAULT_REVIEW / "policy_benchmark"
SOURCES = ROOT.parents[1] / "policy_sources"
EXAMPLES = partial(screw_examples, tag_index=None, fps=30, max_age=None, use_velocity=True)


def train(args):
    splits = load_splits(args.dataset, EXAMPLES, validation_episodes=2, include_tags=False)
    train_x, train_y = (splits["train"][k] for k in ("x", "y"))
    minimum, maximum = train_y.min(axis=(0, 1)), train_y.max(axis=(0, 1))
    mean = train_x.mean(axis=0)
    scale = np.maximum(train_x.std(axis=0), .01)
    center = (maximum + minimum) / 2
    span = np.maximum((maximum - minimum) / 2, 1e-5)
    normalizer = {key: torch.from_numpy(value) for key, value in (
        ("obs_mean", mean), ("obs_scale", scale), ("action_center", center), ("action_scale", span),
    )}
    device = torch.device(args.device)
    tensors = {name: (
        torch.as_tensor(np.clip((data["x"] - mean) / scale, -12, 12), device=device),
        torch.as_tensor((data["y"] - center) / span, device=device),
    ) for name, data in splits.items()}
    x, y = tensors["train"]
    val_x, val_y = tensors["validation"]
    torch.manual_seed(577)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    config = {"global_cond_dim": train_x.shape[1], "input_dim": ACTION_DIM, "horizon": len(FUTURE)}
    model, predict, loss = build_chunk_model(args.model, config, args.sources, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-6)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=3e-5)
    meta = json.loads(args.dataset.with_name("dataset.json").read_text())
    layout = {
        "tag_ids": [], "coordinate_anchor": "policy TCP at current observation",
        "observation_indices_at_30hz": HISTORY.tolist(), "action_indices_at_30hz": FUTURE.tolist(),
        "velocity_features": ["tcp_linear_m_s", "tcp_angular_rad_s", "motor_angular_rad_s"],
        "velocity_intervals_at_30hz": [[-6, -3], [-3, 0]],
        "gripper_observation": meta["gripper_observation"],
    }
    checkout = args.sources / ("lerobot" if args.model == "act" else "robomimic")
    source_revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    output = args.output / args.model
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "policy.pt"
    best_score, best_epoch, history = float("inf"), 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for batch in torch.randperm(len(x), device=device).split(args.batch_size):
            objective = loss(x[batch], y[batch])
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
            total += objective.detach() * len(batch)
        decay.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            model.eval()
            with torch.inference_mode():
                prediction = torch.cat([predict(batch) for batch in val_x.split(args.batch_size)])
                score = (prediction - val_y).square().mean().item()
            entry = {"epoch": epoch, "train_objective": (total / len(x)).item(), "validation_action_mse": score}
            history.append(entry)
            if score < best_score:
                best_score, best_epoch = score, epoch
                best_metrics = metrics(splits["validation"]["y"], prediction.cpu().numpy() * span + center)
                payload = {"architecture": args.model, "model_config": config, "layout": layout,
                           "normalizer": normalizer, "state_dict": model.state_dict(), "epoch": epoch,
                           "source_revision": source_revision}
                temporary = checkpoint.with_suffix(".tmp")
                torch.save(payload, temporary)
                temporary.replace(checkpoint)
            print(json.dumps({**entry, "best_epoch": best_epoch}), flush=True)
    if not best_epoch:
        raise RuntimeError("Training did not yield a finite validation checkpoint")
    report = {"architecture": args.model, "source_revision": source_revision, "model_parameters": sum(p.numel() for p in model.parameters()),
              "dataset": str(args.dataset), "split": {k: {"episodes": v["episodes"], "windows": len(v["x"])} for k, v in splits.items()},
              "best_epoch": best_epoch, "validation_policy": best_metrics, "history": history}
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(best_metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("act", "bc", "bc_gmm"))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive")
    train(args)


if __name__ == "__main__":
    main()
