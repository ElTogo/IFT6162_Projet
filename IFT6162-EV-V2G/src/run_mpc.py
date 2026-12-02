"""Run one complete MPC episode and log the trajectory and solver diagnostics."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from commute import apply_commute, commute_directory
from currency import CAD_PER_EUR

from environment import RESULTS, apply_hydro_demand, make_environment
from hydro_demand import HydroDemand, QUEBEC
from home import HOME_MIN_SOC, apply_home
from metrics import quebec_peaks, record_step, summarize_episode, write_csv
from mpc_teacher import MPCTeacher
from observations import encode_observation
from safety_filter import filter_action


def rollout(env, seed, objective="load_leveling", target_kw=70, *, hydro=None, commute=False,
            perfect_forecast=False, station_trace=False, home=False, min_soc=HOME_MIN_SOC):
    env.reset(seed=seed)
    if home and (commute or objective != "grid_peak"):
        raise ValueError("Home sessions require grid peak mode without workplace sessions.")
    if objective == "grid_peak":
        if hydro is None:
            raise ValueError("Grid peak mode requires Hydro-Québec demand.")
    else:
        hydro = None
        apply_hydro_demand(env)
    teacher = MPCTeacher(objective, station_count=len(env.charging_stations), hard_departure=commute or home)
    mode = "grid_peak_home" if home else "grid_peak_commute" if commute else "grid_peak"
    if home:
        apply_home(env, seed, min_soc=min_soc)
    elif commute:
        apply_commute(env, seed)
    for step in range(env.simulation_length):
        decision_started = perf_counter()
        obs = encode_observation(env, target_kw, hydro=hydro, perfect_forecast=perfect_forecast)
        if objective == "cost":
            obs = np.append(obs, CAD_PER_EUR * np.array(
                [-env.charge_prices[0, step], env.discharge_prices[0, step]]))
        started = perf_counter()
        action = teacher.get_action(obs)
        if (commute or home) and not teacher.last_solve["infeasible"]:
            action, _ = filter_action(env, action, protect_departure=True)
        elapsed = perf_counter() - started
        if not env.action_space.contains(action):
            raise RuntimeError(f"Invalid teacher action at step {step}.")
        runtime = perf_counter() - decision_started
        row = record_step(env, action, runtime, target_kw=target_kw if objective == "load_leveling" else None,
                          hydro=hydro, station_trace=station_trace)
        yield obs, action, dict(
            controller="mpc", seed=seed, scenario="hydro_quebec",
            **row,
            scenario_id=(f"hydro_quebec_{mode}_{env.sim_starting_date.date()}" if hydro is not None
                         else f"hydro_quebec_{target_kw}kw"),
            objective_mode=objective, teacher_runtime_s=elapsed, **teacher.last_solve,
        )
        if row["terminated"] or row["truncated"]:
            break
    if env.current_step != env.simulation_length or not row["terminated"] or row["truncated"]:
        raise RuntimeError(f"Seed {seed} did not terminate normally.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--objective", choices=("cost", "load_leveling", "grid_peak"), default="cost")
    parser.add_argument("--topology", type=Path, help="EV2Gym charging-network topology JSON.")
    parser.add_argument("--commute", action="store_true", help="Use paid weekday commuter sessions.")
    parser.add_argument("--stations", type=int, help="Override the number of commuter stations.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="Hydro-Québec historical CSV for grid peak replay.")
    source.add_argument("--live", action="store_true", help="Start a grid peak simulation from the live feed.")
    args = parser.parse_args()
    if (args.objective == "grid_peak") != bool(args.archive or args.live):
        parser.error("Grid peak mode requires either --archive or --live.")
    if args.commute and args.objective != "grid_peak":
        parser.error("--commute requires grid_peak mode.")
    if args.stations is not None and (args.stations < 1 or not args.commute or args.topology is not None):
        parser.error("--stations requires --commute, a positive count, and the default topology.")
    hydro = HydroDemand.from_live() if args.live else None
    start = hydro.latest.astimezone(QUEBEC) if hydro is not None else None
    if args.archive:
        hydro = HydroDemand.from_archive(args.archive.resolve())
        start = hydro.replay_starts()[-1]
    if args.commute and args.live:
        start = start.replace(hour=5, minute=0)
    env = make_environment(args.seed, topology=args.topology, start=start, stations=args.stations)
    try:
        rows = [row for _, _, row in rollout(env, args.seed, args.objective,
                                             hydro=hydro, commute=args.commute)]
    finally:
        env.close()
    results = RESULTS if args.topology is None else RESULTS / args.topology.stem
    if hydro is not None:
        results /= commute_directory(len(env.charging_stations)) if args.commute else "grid_peak"
    results.mkdir(parents=True, exist_ok=True)
    write_csv(results / "mpc_smoke_test.csv", rows)
    write_csv(results / "mpc_metrics.csv", [summarize_episode(rows)])
    if args.archive and (peaks := quebec_peaks(rows, hydro)):
        write_csv(results / "mpc_quebec_peaks.csv", peaks)
    keys = ("controller", "seed", "scenario", "step", "objective_mode", "teacher_runtime_s",
            "status", "solver_runtime_s", "objective", "infeasible")
    write_csv(results / "mpc_runtime.csv", [{key: row[key] for key in keys} for row in rows])
    failures = sum(row["status"] not in ("optimal", "idle") for row in rows)
    print(f"Completed {len(rows)} steps with {failures} failed solves.")
    if failures:
        raise RuntimeError(f"See {results / 'mpc_runtime.csv'} for failed solves.")


if __name__ == "__main__":
    main()
