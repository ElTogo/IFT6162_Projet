"""Generate whole-episode Hydro-Québec MPC demonstrations."""

from argparse import ArgumentParser
from datetime import timedelta
from pathlib import Path

import numpy as np

from environment import PROJECT, RESULTS, make_environment
from commute import commute_directory
from hydro_demand import HydroDemand
from home import HOME_MIN_SOC, home_directory
from metrics import quebec_peaks, write_csv
from observations import SLOT_WIDTH, SLOTS, base_observation_size, grid_peak_observation_size
from run_mpc import rollout


SPLITS = {"train": range(100, 117), "val": range(117, 120), "test": range(120, 124)}
HOME_SPLITS = {"train": (110, 111), "val": (118,), "test": (123,)}


def home_starts(hydro, days):
    starts = {}
    for seed in (123, 110, 111, 118):
        for offset in range(100):
            start = hydro.consecutive_start(days, seed + offset)
            if all(abs(start.date() - other.date()) > timedelta(days=days)
                   for other in starts.values()):
                starts[seed] = start
                break
        else:
            raise ValueError("Could not choose non-overlapping home weeks and forecast histories.")
    return starts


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
    scenario = parser.add_mutually_exclusive_group()
    scenario.add_argument("--commute", action="store_true", help="Use paid weekday commuter sessions.")
    scenario.add_argument("--home", action="store_true", help="Use consecutive residential episodes.")
    parser.add_argument("--stations", type=int)
    parser.add_argument("--min-soc", type=int, choices=(50, 60, 70, 80))
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--home-split", choices=tuple(HOME_SPLITS))
    args = parser.parse_args()
    stations = args.stations if args.stations is not None else (20 if args.home else SLOTS)
    if (args.commute or args.home) and args.archive is None:
        parser.error("--commute and --home require --archive.")
    if stations < 1 or (stations != SLOTS and not (args.commute or args.home)):
        parser.error("A non-default station count requires --commute or --home and must be positive.")
    if args.days < 1 or ((args.home_split or args.min_soc is not None) and not args.home):
        parser.error("Use positive days and use --home-split and --min-soc only with --home.")
    hydro = HydroDemand.from_archive(args.archive.resolve()) if args.archive else None
    starts = {}
    data_root = PROJECT / "data"
    splits = SPLITS
    if args.home:
        data_root /= home_directory(stations, args.days)
        if args.min_soc is not None:
            data_root = data_root.with_name(f"{data_root.name}_{args.min_soc}soc")
        starts = home_starts(hydro, args.days)
        splits = {args.home_split: HOME_SPLITS[args.home_split]} if args.home_split else HOME_SPLITS
    elif hydro is not None:
        data_root /= commute_directory(stations) if args.commute else "grid_peak"
        seeds = [seed for split in SPLITS.values() for seed in split]
        dates = hydro.replay_starts()
        if len(dates) < len(seeds):
            parser.error(f"The archive needs {len(seeds)} nonoverlapping weekday windows.")
        selected = [dates[index] for index in np.linspace(0, len(dates) - 1, len(seeds), dtype=int)]
        # Interleave dates across splits. Reserve the latest window for test replay.
        order = np.random.default_rng(42).permutation(seeds[:-1]).tolist() + seeds[-1:]
        starts = dict(zip(order, selected, strict=True))
    min_soc = HOME_MIN_SOC if args.min_soc is None else args.min_soc / 100
    datasets = {}
    initial_seed = next(iter(splits.values()))[0]
    env = make_environment(initial_seed, start=starts.get(initial_seed), stations=stations,
                           days=args.days if args.home else None)
    try:
        for name, seeds in splits.items():
            examples = []
            for seed in seeds:
                if hydro is None:
                    episode = list(rollout(env, seed, target_kw=55 if seed % 2 == 0 else 70))
                else:
                    env.sim_starting_date = starts[seed].replace(tzinfo=None)
                    episode = list(rollout(env, seed, objective="grid_peak", hydro=hydro,
                                          commute=args.commute, home=args.home, min_soc=min_soc))
                failures = [row["step"] for _, _, row in episode
                            if row["status"] not in ("optimal", "idle")]
                if failures:
                    raise RuntimeError(f"Seed {seed}: failed solves at {failures}; no labels saved.")
                if args.home and name == "test":
                    directory = RESULTS / data_root.name
                    directory.mkdir(parents=True, exist_ok=True)
                    peaks = quebec_peaks([row for _, _, row in episode], hydro)
                    write_csv(directory / f"mpc_daily_peaks_seed_{seed}.csv", peaks)
                if args.home:
                    print(f"Completed home seed {seed}, starting {starts[seed].date()}.", flush=True)
                examples.extend(episode)
            datasets[name] = examples
    finally:
        env.close()
    for name, examples in datasets.items():
        save_split(name, examples, data_root)


if __name__ == "__main__":
    main()
