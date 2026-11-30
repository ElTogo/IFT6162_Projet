"""Float32 training pairs and episode-disjoint data splits."""

import numpy as np
import torch
from torch.utils.data import TensorDataset

from observations import HORIZON, OBSERVATION_SIZE, SLOT_WIDTH, SLOTS


def load_datasets(train_path, validation_path):
    splits = []
    episode_sets = []
    for path in (train_path, validation_path):
        with np.load(path) as data:
            obs = np.asarray(data["obs"], dtype=np.float32)
            actions = np.asarray(data["action_mpc"], dtype=np.float32)
            episode_ids = data["episode_id"]
        if obs.ndim != 2 or obs.shape[1] != OBSERVATION_SIZE or not len(obs):
            raise ValueError(f"{path}: expected nonempty observations of width {OBSERVATION_SIZE}.")
        if actions.shape != (len(obs), SLOTS) or episode_ids.shape != (len(obs),):
            raise ValueError(f"{path}: expected one action vector and episode ID per observation.")
        if not (np.isfinite(obs).all() and np.isfinite(actions).all()):
            raise ValueError(f"{path}: observations and actions must be finite.")
        if (np.abs(actions) > 1).any():
            raise ValueError(f"{path}: actions must be in [-1, 1].")
        splits.append(TensorDataset(torch.from_numpy(obs), torch.from_numpy(actions)))
        episode_sets.append(set(episode_ids.tolist()))
    if episode_sets[0] & episode_sets[1]:
        raise ValueError("Train and validation episode IDs overlap.")
    return splits


def dummy_dataset(episodes, seed):
    """Generate schema-shaped observations and heuristic labels for a smoke test."""
    rng = np.random.default_rng(seed)
    steps = 112
    count = episodes * steps
    obs = np.zeros((count, OBSERVATION_SIZE), dtype=np.float32)
    slots = obs[:, :SLOTS * SLOT_WIDTH].reshape(count, SLOTS, SLOT_WIDTH)
    occupied = rng.random((count, SLOTS)) < 0.5
    slots[:, :, :] = [1, 0, 60, 5, 50, 0, 11, 11, 22, 22]
    slots[:, :, 1] = rng.uniform(15, 55, occupied.shape)
    slots[:, :, 5] = rng.integers(1, 33, occupied.shape)
    slots[~occupied] = 0

    step = np.tile(np.arange(steps), episodes)
    background = rng.uniform(40, 95, count)
    gap = 70 - background
    context = SLOTS * SLOT_WIDTH
    obs[:, context:context + 6] = np.column_stack(
        (step, steps - step, np.full(count, 0.25), background, np.full(count, -100), gap)
    )
    obs[:, -HORIZON:] = 100 * (step[:, None] + np.arange(HORIZON) < steps)
    per_ev_kw = gap / np.maximum(occupied.sum(axis=1), 1)
    actions = occupied * np.clip(per_ev_kw[:, None] / 22, -0.5, 0.5)
    return TensorDataset(torch.from_numpy(obs), torch.from_numpy(actions.astype(np.float32)))
