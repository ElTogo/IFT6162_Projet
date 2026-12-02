"""Run one seeded, zero-action EV2Gym episode and save its trajectory."""

import csv
import os
import platform
import json
from datetime import timedelta, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import ev2gym
import numpy as np
import yaml
from ev2gym.models.ev2gym_env import EV2Gym
from ev2gym.rl_agent.reward import profit_maximization
from ev2gym.rl_agent.state import V2G_profit_max_loads


PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT / "configs" / "parking_lot.yaml"
RESULTS = PROJECT / "results"


def make_environment(seed, topology=None, start=None, *, stations=None, days=None):
    if topology is not None or start is not None or stations is not None or days is not None:
        config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        if start is not None:
            config.update({key: getattr(start, key)
                           for key in ("year", "month", "day", "hour", "minute")})
    else:
        return _make_environment(seed, CONFIG)
    if days is not None:
        if days < 1 or 1440 % config["timescale"]:
            raise ValueError("Use positive days and a time step that divides a day.")
        config["simulation_length"] = days * (1440 // config["timescale"])
    if stations is not None:
        if topology is not None or stations < 1:
            raise ValueError("Use a positive station count without an explicit topology.")
        config["number_of_charging_stations"] = stations
    if topology is not None:
        topology = Path(topology).resolve()
        with topology.open(encoding="utf-8") as file:
            transformers = json.load(file)
        config.update(
            charging_network_topology=str(topology),
            number_of_transformers=len(transformers),
            number_of_charging_stations=sum(len(tr["charging_stations"]) for tr in transformers.values()),
        )
    with TemporaryDirectory() as directory:
        config_path = Path(directory) / CONFIG.name
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return _make_environment(seed, config_path)


def _make_environment(seed, config_path):
    # The example YAML refers to EV2Gym data using paths relative to its root.
    os.chdir(Path(ev2gym.__file__).resolve().parents[1])
    return EV2Gym(
        config_file=str(config_path),
        seed=seed,
        state_function=V2G_profit_max_loads,
        reward_function=profit_maximization,
    )


def apply_hydro_demand(env):
    """Replace the background load shape after reset, preserving its mean."""
    path = PROJECT / "data" / "hydro_quebec_demand.csv"
    with path.open(newline="", encoding="utf-8") as file:
        hourly = {row["date"]: float(row["moyenne_mw"]) for row in csv.DictReader(file)}

    start = env.sim_date.replace(tzinfo=ZoneInfo("America/Toronto")).astimezone(timezone.utc)
    demand = []
    for step in range(env.simulation_length):
        interval = start + timedelta(minutes=env.timescale * step)
        # The archive timestamps each hourly average at the end of its hour.
        end = interval.replace(minute=0) + timedelta(hours=1)
        demand.append(hourly[end.isoformat()])

    demand = np.array(demand)
    demand /= demand.mean()
    for transformer in env.transformers:
        mean_kw = transformer.inflexible_load[:env.simulation_length].mean()
        transformer.inflexible_load = mean_kw * demand
        transformer.inflexible_load_forecast.fill(mean_kw)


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
