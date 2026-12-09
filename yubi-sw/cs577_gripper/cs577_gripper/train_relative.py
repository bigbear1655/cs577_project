"""``lerobot-train`` with anchor-relative TCP poses.

Same CLI as ``lerobot-train`` (LeRobot 0.4.4). The only change is that the
dataset is wrapped in ``RelativePoseDataset`` using the window the chosen policy
asks for, so Diffusion Policy and ACT can share one policy dataset:

  python -m cs577_gripper.train_relative --dataset.repo_id=local/cs577-policy \
      --dataset.root=data/policy_30hz --policy.type=diffusion --policy.n_obs_steps=2 ...
"""

from .relative import RelativePoseDataset


def main():
    from lerobot.scripts import lerobot_train

    make_dataset = lerobot_train.make_dataset

    def make_relative_dataset(cfg):
        dataset = make_dataset(cfg)
        return RelativePoseDataset(
            dataset, cfg.policy.observation_delta_indices, cfg.policy.action_delta_indices)

    lerobot_train.make_dataset = make_relative_dataset
    lerobot_train.main()


if __name__ == "__main__":
    main()
