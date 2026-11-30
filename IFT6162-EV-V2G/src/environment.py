"""Run one seeded, zero-action EV2Gym episode and save its trajectory."""

import csv
import os
import platform
from importlib.metadata import version
from pathlib import Path

import ev2gym
import numpy as np
from ev2gym.models.ev2gym_env import EV2Gym
from ev2gym.rl_agent.reward import profit_maximization
from ev2gym.rl_agent.state import V2G_profit_max_loads


PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT / "configs" / "parking_lot.yaml"
RESULTS = PROJECT / "results"


def make_environment(seed):
    # The example YAML refers to EV2Gym data using paths relative to its root.
    os.chdir(Path(ev2gym.__file__).resolve().parents[1])
    return EV2Gym(
        config_file=str(CONFIG),
        seed=seed,
        state_function=V2G_profit_max_loads,
        reward_function=profit_maximization,
    )


def main():
    seed = 42
    env = make_environment(seed)
    observation, _ = env.reset(seed=seed)
    action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)

    summary = [
        f"Python: {platform.python_version()}",
        f"EV2Gym: {version('ev2gym')}",
        f"Gymnasium: {version('gymnasium')}",
        f"NumPy: {version('numpy')}",
        "Config: configs/parking_lot.yaml",
        f"Seed: {seed}",
        "Controller: zero action on every port",
        f"Charging stations: {len(env.charging_stations)}",
        f"Ports: {env.number_of_ports}",
        f"V2G enabled: {env.config['v2g_enabled']}",
        f"Sample period: {env.timescale} minutes",
        f"Configured episode length: {env.simulation_length} steps",
        "Observation function: V2G_profit_max_loads",
        "Observation scope: smoke test only; includes future simulator prices",
        f"Reset observation shape: {observation.shape}",
        f"Action shape: {action.shape}",
        f"Action range: [{env.action_space.low.min()}, {env.action_space.high.max()}]",
    ]

    rows = []
    for step in range(env.simulation_length):
        timestamp = env.sim_date.isoformat(sep=" ")
        _, reward, terminated, truncated, _ = env.step(action)
        rows.append((
            step,
            timestamp,
            reward,
            env.current_power_usage[step],
            env.current_evs_parked,
            terminated,
            truncated,
        ))
        if terminated or truncated:
            break

    env.close()
    if len(rows) != env.simulation_length or not terminated or truncated:
        raise RuntimeError("Episode did not terminate at the configured length.")

    with (RESULTS / "smoke_test_trajectory.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "step", "interval_start", "reward", "ev_power_kw",
            "evs_parked_after_step", "terminated", "truncated",
        ])
        writer.writerows(rows)

    summary.append(f"Completed episode length: {len(rows)} steps")
    summary.extend(["", "Exact YAML used", CONFIG.read_text(encoding="utf-8")])
    (RESULTS / "environment_info.txt").write_text("\n".join(summary), encoding="utf-8")
    print(f"Completed {len(rows)} steps. Summary and trajectory saved to {RESULTS}.")


if __name__ == "__main__":
    main()
