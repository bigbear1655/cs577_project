"""Anchor-relative TCP poses for policy training and deployment (UMI-style).

The policy dataset stores absolute TCP poses (``xyz`` + rotation) followed by
gripper joints in ``observation.state`` and ``action``. Window lengths are not
stored: LeRobot slices them per policy (``n_obs_steps``/``horizon`` for
Diffusion Policy, ``chunk_size`` for ACT). This module re-expresses every pose in
a window relative to the anchor, the TCP pose at the current observation, so
that neither the PICO/Quest origin nor the robot base enters the policy.

    relative = anchor^-1 * absolute          (training / observation)
    absolute = anchor * relative             (deployment, anchor from robot FK)

Gripper joints stay absolute. Only numpy and scipy are needed here; torch is
imported lazily by the training wrapper.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


LAYOUT_FILE = "meta/policy_layout.json"
ROTATION_SIZES = {"rot6d": 6, "quat": 4}


def load_layout(root):
    return json.loads((Path(root) / LAYOUT_FILE).read_text(encoding="utf-8"))


def rotation_to_vector(rotation, kind):
    """Encode scipy rotations as rot6d (first two matrix columns) or xyzw quaternions."""
    if kind == "rot6d":
        matrix = rotation.as_matrix()
        return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1)
    if kind == "quat":
        quaternion = rotation.as_quat()
        return np.where(quaternion[..., 3:] < 0, -quaternion, quaternion)
    raise ValueError(f"unknown rotation representation {kind!r}")


def vector_to_rotation(vector, kind):
    vector = np.asarray(vector, dtype=np.float64)
    if kind == "rot6d":
        first = vector[..., 0:3] / np.linalg.norm(vector[..., 0:3], axis=-1, keepdims=True)
        second = vector[..., 3:6] - np.sum(first * vector[..., 3:6], axis=-1, keepdims=True) * first
        second /= np.linalg.norm(second, axis=-1, keepdims=True)
        matrix = np.stack([first, second, np.cross(first, second)], axis=-1)
        return Rotation.from_matrix(matrix.reshape(-1, 3, 3))
    if kind == "quat":
        return Rotation.from_quat(vector.reshape(-1, 4))
    raise ValueError(f"unknown rotation representation {kind!r}")


def _split(values, layout):
    values = np.asarray(values, dtype=np.float64)
    start, stop = layout["pose_slice"]
    pose = values[..., start:stop]
    return values, pose[..., :3], vector_to_rotation(pose[..., 3:], layout["rotation"])


def _join(values, xyz, rotation, layout):
    start, stop = layout["pose_slice"]
    out = values.copy()
    flat = out.reshape(-1, out.shape[-1])
    flat[:, start:start + 3] = np.asarray(xyz).reshape(-1, 3)
    flat[:, start + 3:stop] = rotation_to_vector(rotation, layout["rotation"])
    return out


def relative_to_anchor(values, anchor, layout):
    """Express the TCP poses in ``values`` (..., D) in the frame of ``anchor`` (D,) or (..., D)."""
    values, xyz, rotation = _split(values, layout)
    _, anchor_xyz, anchor_rotation = _split(np.broadcast_to(anchor, values.shape), layout)
    inverse = anchor_rotation.inv()
    relative_xyz = inverse.apply((xyz - anchor_xyz).reshape(-1, 3))
    return _join(values, relative_xyz, inverse * rotation, layout)


def absolute_from_anchor(values, anchor, layout):
    """Inverse of :func:`relative_to_anchor`; for deployment pass the robot's current TCP as anchor."""
    values, xyz, rotation = _split(values, layout)
    _, anchor_xyz, anchor_rotation = _split(np.broadcast_to(anchor, values.shape), layout)
    absolute_xyz = anchor_xyz.reshape(-1, 3) + anchor_rotation.apply(xyz.reshape(-1, 3))
    return _join(values, absolute_xyz, anchor_rotation * rotation, layout)


def window_indices(length, offsets):
    """LeRobot's clamped window indices: rows are anchors, columns are offsets."""
    return np.clip(np.arange(length)[:, None] + np.asarray(offsets)[None, :], 0, length - 1)


def relative_windows(states, actions, layout, observation_offsets, action_offsets):
    """Anchor-relative windows for one episode, matching what the training wrapper yields."""
    anchors = states
    observation = states[window_indices(len(states), observation_offsets)]
    action = actions[window_indices(len(actions), action_offsets)]
    return (relative_to_anchor(observation, anchors[:, None, :], layout),
            relative_to_anchor(action, anchors[:, None, :], layout))


def _feature_stats(values, template):
    values = values.reshape(-1, values.shape[-1])
    stats = {}
    for name in template:
        if name == "mean":
            stats[name] = values.mean(axis=0)
        elif name == "std":
            stats[name] = values.std(axis=0)
        elif name == "min":
            stats[name] = values.min(axis=0)
        elif name == "max":
            stats[name] = values.max(axis=0)
        elif name == "count":
            stats[name] = np.array([len(values)])
        elif name.startswith("q") and name[1:].isdigit():
            stats[name] = np.quantile(values, int(name[1:]) / 100, axis=0)
    return stats


def relative_stats(episodes, layout, observation_offsets, action_offsets, template):
    """Normalization statistics of the anchor-relative state and action windows."""
    observations, actions = [], []
    for states, episode_actions in episodes:
        observation, action = relative_windows(
            states, episode_actions, layout, observation_offsets, action_offsets)
        observations.append(observation.reshape(-1, observation.shape[-1]))
        actions.append(action.reshape(-1, action.shape[-1]))
    return {
        "observation.state": _feature_stats(np.concatenate(observations), template["observation.state"]),
        "action": _feature_stats(np.concatenate(actions), template["action"]),
    }


class RelativePoseDataset:
    """Wrap a LeRobotDataset so that state/action windows are anchor-relative.

    Attribute access falls through to the wrapped dataset, so LeRobot's training
    loop (sampler, meta, num_frames, ...) keeps working. ``meta.stats`` is
    replaced with statistics of the relative windows at construction time.
    """

    def __init__(self, dataset, observation_offsets, action_offsets):
        self._dataset = dataset
        self.layout = load_layout(dataset.root)
        self.observation_offsets = list(observation_offsets or [0])
        self.action_offsets = list(action_offsets)
        if 0 not in self.observation_offsets:
            raise ValueError("the observation window must contain the current frame (offset 0)")
        self._anchor = self.observation_offsets.index(0)
        dataset.meta.stats.update(relative_stats(
            self._episode_arrays(), self.layout, self.observation_offsets, self.action_offsets,
            {key: dataset.meta.stats[key] for key in ("observation.state", "action")}))

    def _episode_arrays(self):
        table = self._dataset.hf_dataset.with_format("numpy")
        episode = np.asarray(table["episode_index"]).reshape(-1)
        states = np.asarray(table["observation.state"], dtype=np.float64)
        actions = np.asarray(table["action"], dtype=np.float64)
        order = np.argsort(np.asarray(table["index"]).reshape(-1), kind="stable")
        episode, states, actions = episode[order], states[order], actions[order]
        return [(states[episode == e], actions[episode == e]) for e in np.unique(episode)]

    def __len__(self):
        return len(self._dataset)

    def __getattr__(self, name):
        if name.startswith("_"):  # keep pickling (DataLoader workers) from recursing
            raise AttributeError(name)
        return getattr(self._dataset, name)

    def __getitem__(self, index):
        import torch

        item = self._dataset[index]
        state = item["observation.state"].double().numpy()
        anchor = state[self._anchor] if state.ndim == 2 else state
        item["observation.state"] = torch.from_numpy(
            relative_to_anchor(state, anchor, self.layout)).to(item["observation.state"].dtype)
        item["action"] = torch.from_numpy(
            relative_to_anchor(item["action"].double().numpy(), anchor, self.layout)).to(item["action"].dtype)
        return item
