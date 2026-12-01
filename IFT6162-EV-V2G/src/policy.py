"""MLP that maps the shared observation to one normalized action per charger."""

import torch
from torch import nn

from observations import OBSERVATION_SIZE, SLOTS, encode_observation
from safety_filter import filter_action


class Policy(nn.Module):
    def __init__(self, observation_size=OBSERVATION_SIZE):
        super().__init__()
        # Buffers are saved with the model and are excluded from Adam.
        self.register_buffer("mean", torch.zeros(observation_size))
        self.register_buffer("scale", torch.ones(observation_size))
        self.network = nn.Sequential(
            nn.Linear(observation_size, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, SLOTS), nn.Tanh(),
        )

    def fit_normalization(self, observations):
        std = observations.std(dim=0, unbiased=False)
        self.mean.copy_(observations.mean(dim=0))
        self.scale.copy_(torch.where(std > 1e-6, std, 1.0))

    def forward(self, observation):
        return self.network((observation - self.mean) / self.scale)

    def action_for_environment(self, env, target_kw=70, *, hydro=None):
        """Return a filtered EV2Gym command and its intervention log."""
        return self.action_for_observation(env, encode_observation(env, target_kw, hydro=hydro))

    @torch.inference_mode()
    def action_for_observation(self, env, observation):
        """Filter the policy prediction for an already encoded observation."""
        if observation.shape != (self.mean.numel(),):
            raise ValueError("The environment does not match this policy's observation schema.")
        raw = self(torch.as_tensor(observation, dtype=self.mean.dtype, device=self.mean.device))
        return filter_action(env, raw.cpu().numpy())


def load_policy(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    policy = Policy(state["mean"].numel())
    policy.load_state_dict(state)
    return policy.eval()
