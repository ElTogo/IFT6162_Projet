"""MLP that maps the shared observation to one normalized action per charger."""

import torch
from torch import nn

from observations import OBSERVATION_SIZE, SLOTS


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        # Buffers are saved with the model and are excluded from Adam.
        self.register_buffer("mean", torch.zeros(OBSERVATION_SIZE))
        self.register_buffer("scale", torch.ones(OBSERVATION_SIZE))
        self.network = nn.Sequential(
            nn.Linear(OBSERVATION_SIZE, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, SLOTS), nn.Tanh(),
        )

    def fit_normalization(self, observations):
        std = observations.std(dim=0, unbiased=False)
        self.mean.copy_(observations.mean(dim=0))
        self.scale.copy_(torch.where(std > 1e-6, std, 1.0))

    def forward(self, observation):
        return self.network((observation - self.mean) / self.scale)


def load_policy(path):
    policy = Policy()
    policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return policy.eval()
