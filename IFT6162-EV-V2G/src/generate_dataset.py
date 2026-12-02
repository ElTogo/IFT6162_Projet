"""Generate whole-episode Hydro-Québec MPC demonstrations."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from environment import PROJECT, make_environment
from commute import commute_directory
from hydro_demand import HydroDemand
from observations import SLOT_WIDTH, SLOTS, base_observation_size, grid_peak_observation_size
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
    stations = actions.shape[1] if actions.ndim == 2 else 0
    occupied = obs[:, :stations * SLOT_WIDTH:SLOT_WIDTH] == 1
    if (not stations or obs.shape not in ((len(rows), base_observation_size(stations)),
                          (len(rows), grid_peak_observation_size(stations)))
            or actions.shape != (len(rows), stations)
            or not (np.isfinite(obs).all() and np.isfinite(actions).all() and np.isfinite(runtime).all())
            or (np.abs(actions) > 1).any() or actions[~occupied].any()):
        raise ValueError(f"Invalid observations, timing, or actions in {name}.")
    if len(set(zip(episode_ids, step))) != len(rows):
        raise ValueError(f"Duplicate episode/timestep rows in {name}.")
    folder = data_root / name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "mpc.npz", obs=obs, action_mpc=actions, episode_id=episode_ids,
        seed=seed, time_index=step, scenario_id=np.array([row.get("scenario_id", row["scenario"]) for row in rows]),
        teacher_runtime_s=runtime,
    )
    print(f"{name}: {len(set(seed))} episodes, {len(rows)} rows.", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Historical CSV. Enables provincial grid peak labels.")
    parser.add_argument("--commute", action="store_true", help="Use paid weekday commuter sessions.")
    parser.add_argument("--stations", type=int, default=SLOTS)
    args = parser.parse_args()
    if args.commute and args.archive is None:
        parser.error("--commute requires --archive.")
    if args.stations < 1 or (args.stations != SLOTS and not args.commute):
        parser.error("A non-default station count requires --commute and must be positive.")
    hydro = HydroDemand.from_archive(args.archive.resolve()) if args.archive else None
    starts = {}
    data_root = PROJECT / "data"
    if hydro is not None:
        data_root /= commute_directory(args.stations) if args.commute else "grid_peak"
        seeds = [seed for split in SPLITS.values() for seed in split]
        dates = hydro.replay_starts()
        if len(dates) < len(seeds):
            parser.error(f"The archive needs {len(seeds)} nonoverlapping weekday windows.")
        selected = [dates[index] for index in np.linspace(0, len(dates) - 1, len(seeds), dtype=int)]
        # Interleave dates across splits. Reserve the latest window for test replay.
        order = np.random.default_rng(42).permutation(seeds[:-1]).tolist() + seeds[-1:]
        starts = dict(zip(order, selected, strict=True))
    datasets = {}
    env = make_environment(100, start=starts.get(100), stations=args.stations)
    try:
        for name, seeds in SPLITS.items():
            examples = []
            for seed in seeds:
                if hydro is None:
                    episode = list(rollout(env, seed, target_kw=55 if seed % 2 == 0 else 70))
                else:
                    env.sim_starting_date = starts[seed].replace(tzinfo=None)
                    episode = list(rollout(env, seed, objective="grid_peak", hydro=hydro,
                                          commute=args.commute))
                failures = [row["step"] for _, _, row in episode
                            if row["status"] not in ("optimal", "idle")]
                if failures:
                    raise RuntimeError(f"Seed {seed}: failed solves at {failures}; no labels saved.")
                examples.extend(episode)
            datasets[name] = examples
    finally:
        env.close()
    for name, examples in datasets.items():
        save_split(name, examples, data_root)


if __name__ == "__main__":
    main()
