"""Use upstream ACT and robomimic networks with the Small Screw state and action layout."""

from collections import OrderedDict
import sys

import torch
from torch.nn import functional as F


def build_chunk_model(architecture, config, sources, device):
    """Return the model, normalized chunk predictor, and training objective."""
    features, action_dim, horizon = (config[k] for k in ("global_cond_dim", "input_dim", "horizon"))
    if architecture == "act":
        sys.path.insert(0, str(sources / "lerobot/src"))
        sys.path.insert(1, str(sources / "act_deps"))
        from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy

        state, velocity = "observation.state", "observation.environment_state"
        model = ACTPolicy(ACTConfig(
            input_features={state: PolicyFeature(FeatureType.STATE, (30,)),
                            velocity: PolicyFeature(FeatureType.ENV, (features - 30,))},
            output_features={"action": PolicyFeature(FeatureType.ACTION, (action_dim,))},
            normalization_mapping={"STATE": NormalizationMode.IDENTITY, "ACTION": NormalizationMode.IDENTITY},
            chunk_size=horizon, n_action_steps=horizon, dim_model=64, n_heads=4, dim_feedforward=256,
            n_encoder_layers=2, n_decoder_layers=1, n_vae_encoder_layers=2, latent_dim=8,
            pretrained_backbone_weights=None, device=torch.device(device).type,
        )).to(device)

        def predict(x):
            return model.predict_action_chunk({state: x[:, :30], velocity: x[:, 30:]})

        def loss(x, y):
            padding = torch.zeros(y.shape[:2], device=y.device, dtype=torch.bool)
            return model({state: x[:, :30], velocity: x[:, 30:], "action": y, "action_is_pad": padding})[0]

    elif architecture in ("bc", "bc_gmm"):
        sys.path.insert(0, str(sources / "robomimic"))
        from robomimic.models.policy_nets import ActorNetwork, GMMActorNetwork
        from robomimic.utils import obs_utils

        obs_utils.initialize_obs_utils_with_obs_specs({"obs": {"low_dim": ["state"]}})
        encoders = {"low_dim": {"core_class": None, "obs_randomizer_class": None, "obs_randomizer_kwargs": None}}
        actor = ActorNetwork if architecture == "bc" else GMMActorNetwork
        model = actor(OrderedDict(state=(features,)), horizon * action_dim, (128, 128),
                      encoder_kwargs=encoders).to(device)
        if architecture == "bc":
            def predict(x):
                return model({"state": x}).reshape(-1, horizon, action_dim)

            def loss(x, y):
                return F.mse_loss(predict(x), y)
        else:
            def predict(x):
                # The highest-weight component gives a repeatable single-mode plan.
                distribution = model.forward_train({"state": x})
                mode = distribution.mixture_distribution.logits.argmax(dim=-1)
                means = distribution.component_distribution.base_dist.loc
                return means[torch.arange(len(x), device=x.device), mode].reshape(-1, horizon, action_dim)

            def loss(x, y):
                return -model.forward_train({"state": x}).log_prob(y.flatten(1)).mean() / (horizon * action_dim)
    else:
        raise ValueError(f"Unsupported benchmark architecture: {architecture}")
    return model, predict, loss
