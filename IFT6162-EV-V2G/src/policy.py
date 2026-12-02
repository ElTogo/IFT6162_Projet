"""MLP that maps the shared observation to one normalized action per charger."""

import json
from time import perf_counter

import torch
from torch import nn

from observations import OBSERVATION_SIZE, SLOTS, encode_observation
from mpc_teacher import MPCTeacher
from safety_filter import filter_action

HIDDEN_LAYERS = (256, 256)


class Policy(nn.Module):
    def __init__(self, observation_size=OBSERVATION_SIZE, action_size=SLOTS, hidden_layers=HIDDEN_LAYERS):
        super().__init__()
        # Buffers are saved with the model and are excluded from Adam.
        self.register_buffer("mean", torch.zeros(observation_size))
        self.register_buffer("scale", torch.ones(observation_size))
        self.network = nn.Sequential(
            nn.Linear(observation_size, hidden_layers[0]), nn.ReLU(),
            nn.Linear(hidden_layers[0], hidden_layers[1]), nn.ReLU(),
            nn.Linear(hidden_layers[1], action_size), nn.Tanh(),
        )

    def fit_normalization(self, observations):
        std = observations.std(dim=0, unbiased=False)
        self.mean.copy_(observations.mean(dim=0))
        self.scale.copy_(torch.where(std > 1e-6, std, 1.0))

    def forward(self, observation):
        return self.network((observation - self.mean) / self.scale)

    def action_for_environment(self, env, target_kw=70, *, hydro=None, commute=False):
        """Return a filtered EV2Gym command and its intervention log."""
        return self.action_for_observation(env, encode_observation(env, target_kw, hydro=hydro),
                                           commute=commute)

    @torch.inference_mode()
    def action_for_observation(self, env, observation, *, commute=False):
        """Filter the policy prediction for an already encoded observation."""
        if observation.shape != (self.mean.numel(),):
            raise ValueError("The environment does not match this policy's observation schema.")
        started = perf_counter()
        raw = self(torch.as_tensor(observation, dtype=self.mean.dtype, device=self.mean.device))
        raw = raw.cpu().numpy()
        return dispatch_learned_action(env, observation, raw, perf_counter() - started, commute)


def dispatch_learned_action(env, observation, raw, inference_s, protect_departure):
    """Apply identical safety and recovery rules to learned controller requests."""
    if not protect_departure:
        return filter_action(env, raw)
    recovering = any(ev is not None and ev.current_capacity < ev.desired_capacity
                     for station in env.charging_stations for ev in station.evs_connected)
    command = raw
    if recovering:
        teacher = MPCTeacher("grid_peak", station_count=len(env.charging_stations),
                             hard_departure=True)
        command = teacher.get_action(observation)
        if teacher.last_solve["infeasible"] or teacher.last_solve["objective"] is None:
            raise RuntimeError("Could not plan a feasible departure recovery.")
    started = perf_counter()
    action, diagnostics = filter_action(env, command, protect_departure=True)
    diagnostics["filter_runtime_s"] = perf_counter() - started
    diagnostics["inference_runtime_s"] = inference_s
    diagnostics["raw_action"] = json.dumps(raw.tolist())
    diagnostics["filter_intervened"] = bool(recovering or diagnostics["filter_intervened"])
    diagnostics["departure_recovery_mpc"] = recovering
    return action, diagnostics


def load_policy(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    hidden_layers = (state["network.0.bias"].numel(), state["network.2.bias"].numel())
    policy = Policy(state["mean"].numel(), state["network.4.bias"].numel(), hidden_layers)
    policy.load_state_dict(state)
    return policy.eval()
