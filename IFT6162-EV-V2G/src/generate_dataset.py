"""Generate whole-episode Hydro-Québec load-leveling demonstrations."""

import numpy as np

from environment import PROJECT, make_environment
from observations import OBSERVATION_SIZE, SLOT_WIDTH, SLOTS
from run_mpc import rollout


SPLITS = {"train": range(100, 117), "val": range(117, 120), "test": range(120, 124)}


def save_split(name, examples, data_root=PROJECT / "data"):
    obs, actions, rows = zip(*examples)
    obs = np.asarray(obs, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    seed = np.array([row["seed"] for row in rows])
    step = np.array([row["step"] for row in rows])
    runtime = np.array([row["teacher_runtime_s"] for row in rows])
    episode_ids = np.array([f"hydro_quebec_{value}" for value in seed])
    occupied = obs[:, :SLOTS * SLOT_WIDTH:SLOT_WIDTH] == 1
    if (obs.shape != (len(rows), OBSERVATION_SIZE) or actions.shape != (len(rows), SLOTS)
            or not (np.isfinite(obs).all() and np.isfinite(actions).all() and np.isfinite(runtime).all())
            or (np.abs(actions) > 1).any() or actions[~occupied].any()):
        raise ValueError(f"Invalid observations, timing, or actions in {name}.")
    if len(set(zip(episode_ids, step))) != len(rows):
        raise ValueError(f"Duplicate episode/timestep rows in {name}.")
    folder = data_root / name
    folder.mkdir(exist_ok=True)
    np.savez_compressed(
        folder / "mpc.npz", obs=obs, action_mpc=actions, episode_id=episode_ids,
        seed=seed, time_index=step, scenario_id=np.array([row.get("scenario_id", row["scenario"]) for row in rows]),
        teacher_runtime_s=runtime,
    )
    print(f"{name}: {len(set(seed))} episodes, {len(rows)} rows.", flush=True)


def main():
    env = make_environment(100)
    datasets = {}
    try:
        for name, seeds in SPLITS.items():
            examples = []
            for seed in seeds:
                target_kw = 55 if seed % 2 == 0 else 70
                episode = list(rollout(env, seed, target_kw=target_kw))
                failures = [row["step"] for _, _, row in episode
                            if row["status"] not in ("optimal", "idle")]
                if failures:
                    raise RuntimeError(f"Seed {seed}: failed solves at {failures}; no labels saved.")
                examples.extend(episode)
                if seed == 105:
                    times = [row["teacher_runtime_s"] for _, _, row in examples]
                    print(f"Six-episode pilot passed. Median decision {1000*np.median(times):.2f} ms.", flush=True)
            datasets[name] = examples
    finally:
        env.close()
    for name, examples in datasets.items():
        save_split(name, examples)


if __name__ == "__main__":
    main()
