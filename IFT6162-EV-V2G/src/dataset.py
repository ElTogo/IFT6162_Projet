"""Float32 training pairs and episode-disjoint data splits."""

import numpy as np
import torch
from torch.utils.data import TensorDataset

from observations import HORIZON, OBSERVATION_SIZE, SLOT_WIDTH, SLOTS, grid_peak_observation_size


def load_datasets(train_path, validation_path):
    splits = []
    episode_sets = []
    seed_sets = []
    for path in (train_path, validation_path):
        with np.load(path) as data:
            obs = np.asarray(data["obs"], dtype=np.float32)
            actions = np.asarray(data["action_mpc"], dtype=np.float32)
            episode_ids = data["episode_id"]
            seeds = data["seed"]
            steps = data["time_index"]
        stations = actions.shape[1] if actions.ndim == 2 else 0
        supported_widths = {grid_peak_observation_size(stations)}
        if stations == SLOTS:
            supported_widths.add(OBSERVATION_SIZE)
        if obs.ndim != 2 or not len(obs) or not stations or obs.shape[1] not in supported_widths:
            raise ValueError(f"{path}: expected a supported observation schema.")
        if actions.shape != (len(obs), stations) or any(
            column.shape != (len(obs),) for column in (episode_ids, seeds, steps)
        ):
            raise ValueError(f"{path}: expected an action, episode ID, seed, and step per observation.")
        if not (np.isfinite(obs).all() and np.isfinite(actions).all()):
            raise ValueError(f"{path}: observations and actions must be finite.")
        if (np.abs(actions) > 1).any():
            raise ValueError(f"{path}: actions must be in [-1, 1].")
        slot_end = stations * SLOT_WIDTH
        slots = obs[:, :slot_end].reshape(-1, stations, SLOT_WIDTH)
        occupancy = slots[:, :, 0]
        empty = occupancy == 0
        if (not np.isin(occupancy, (0, 1)).all() or slots[empty].any()
                or actions[empty].any() or not np.array_equal(obs[:, slot_end], steps)):
            raise ValueError(f"{path}: occupancy, empty-slot labels, or clock do not match the feature schema.")
        splits.append(TensorDataset(torch.from_numpy(obs), torch.from_numpy(actions)))
        episode_sets.append(set(episode_ids.tolist()))
        seed_sets.append(set(seeds.tolist()))
    if any(left.shape[1] != right.shape[1] for left, right in
           zip(splits[0].tensors, splits[1].tensors, strict=True)):
        raise ValueError("Train and validation observation schemas differ.")
    if episode_sets[0] & episode_sets[1]:
        raise ValueError("Train and validation episode IDs overlap.")
    if seed_sets[0] & seed_sets[1]:
        raise ValueError("Train and validation seeds overlap.")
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
