"""Run one complete MPC episode and log the trajectory and solver diagnostics."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from environment import RESULTS, apply_hydro_demand, make_environment
from metrics import transformer_measurements, write_csv
from mpc_teacher import MPCTeacher
from observations import encode_observation


def rollout(env, seed, objective="load_leveling", target_kw=70):
    env.reset(seed=seed)
    apply_hydro_demand(env)
    teacher = MPCTeacher(objective, station_count=len(env.charging_stations))
    for step in range(env.simulation_length):
        obs = encode_observation(env, target_kw)
        if objective == "cost":
            obs = np.append(obs, [-env.charge_prices[0, step], env.discharge_prices[0, step]])
        started = perf_counter()
        action = teacher.get_action(obs)
        elapsed = perf_counter() - started
        if not env.action_space.contains(action):
            raise RuntimeError(f"Invalid teacher action at step {step}.")
        _, reward, terminated, truncated, stats = env.step(action.copy())
        yield obs, action, dict(
            controller="mpc", seed=seed, scenario=f"hydro_quebec_{target_kw}kw", step=step,
            objective_mode=objective, teacher_runtime_s=elapsed, **teacher.last_solve,
            actions=json.dumps(action.tolist()),
            **transformer_measurements(env.transformers, step, env.timescale / 60), reward=reward,
            terminated=terminated, truncated=truncated,
            battery_degradation=stats.get("battery_degradation") if terminated else None,
        )
        if terminated or truncated:
            break
    if env.current_step != env.simulation_length or not terminated or truncated:
        raise RuntimeError(f"Seed {seed} did not terminate normally.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--objective", choices=("cost", "load_leveling"), default="cost")
    parser.add_argument("--topology", type=Path, help="EV2Gym charging-network topology JSON.")
    args = parser.parse_args()
    env = make_environment(args.seed, topology=args.topology)
    try:
        rows = [row for _, _, row in rollout(env, args.seed, args.objective)]
    finally:
        env.close()
    results = RESULTS if args.topology is None else RESULTS / args.topology.stem
    results.mkdir(parents=True, exist_ok=True)
    write_csv(results / "mpc_smoke_test.csv", rows)
    keys = ("controller", "seed", "scenario", "step", "objective_mode", "teacher_runtime_s",
            "status", "solver_runtime_s", "objective", "infeasible")
    write_csv(results / "mpc_runtime.csv", [{key: row[key] for key in keys} for row in rows])
    failures = sum(row["status"] not in ("optimal", "idle") for row in rows)
    print(f"Completed {len(rows)} steps with {failures} failed solves.")
    if failures:
        raise RuntimeError(f"See {results / 'mpc_runtime.csv'} for failed solves.")


if __name__ == "__main__":
    main()
