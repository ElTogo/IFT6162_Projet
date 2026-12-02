"""Export the matched SoC sweep, including measured per-port MPC power."""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from environment import PROJECT, RESULTS, make_environment
from home import apply_home
from hydro_demand import QUEBEC


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def station_power(env, rows):
    """Recover per-port measurements by replaying the stored commands, without solving MPC."""
    for row in rows:
        env.step(np.asarray(json.loads(row["actions"]), dtype=float))
        values = [float(station.current_power_output) for station in env.charging_stations]
        np.testing.assert_allclose(sum(values), float(row["ev_power_kw"]), atol=1e-6, rtol=0)
        np.testing.assert_allclose(sum(tr.current_power for tr in env.transformers),
                                   float(row["p_grid_kw"]), atol=1e-6, rtol=0)
        yield [round(value, 5) for value in values]


def export():
    reserves = (50, 60, 70, 80)
    data = {}
    env = None
    try:
        for reserve in reserves:
            folder = f"daily_peak_home_hedged_{reserve}soc_mlp256"
            directory = RESULTS / folder
            metadata = json.loads((PROJECT / "models" / folder / "training_config.json").read_text())
            if metadata["min_soc"] != reserve / 100 or metadata["currency"] != "CAD":
                raise ValueError(f"Unexpected experiment settings for {folder}.")
            controllers = ["online_mpc", metadata["selected"]["neural"], metadata["selected"]["forest"]]
            metrics = read_rows(directory / "heldout_metrics.csv")
            peaks = {(row["controller"], int(row["seed"]), row["quebec_date"]): float(row["peak_reduction_kw"])
                     for row in read_rows(directory / "heldout_daily_peaks.csv")}
            sweep = read_rows(RESULTS / "soc_sweep_summary.csv")
            aggregate = [next(row for row in sweep if int(row["min_soc_percent"]) == reserve
                              and row["controller"] == name) for name in controllers]
            summary = [[int(row[key]) for key in ("days_shaved", "days_target_met", "days_raised")]
                       + [float(row["mean_weekly_energy_cost_cad"])] for row in aggregate]
            weeks = []
            for seed in metadata["splits"]["test"]:
                start = datetime.fromisoformat(metadata["start_dates"][str(seed)])
                trajectories = [read_rows(directory / f"{controller}_seed_{seed}.csv")
                                for controller in controllers]
                if env is None:
                    env = make_environment(seed, start=start, days=metadata["days"],
                                           stations=metadata["stations"])
                env.sim_starting_date = start
                env.reset(seed=seed)
                apply_home(env, seed, min_soc=reserve / 100)
                days = {}
                for powers, *records in zip(station_power(env, trajectories[0]), *trajectories, strict=True):
                    mpc, neural, forest = records
                    stamp = mpc["quebec_interval"]
                    demand = mpc["quebec_demand_mw"]
                    if any((row["quebec_interval"], row["quebec_demand_mw"], row["p_limit_kw"])
                           != (stamp, demand, mpc["p_limit_kw"]) for row in (neural, forest)):
                        raise ValueError(f"Controller traces do not align for seed {seed}.")
                    local = datetime.fromisoformat(stamp).astimezone(QUEBEC)
                    date = local.date().isoformat()
                    day = days.setdefault(date, dict(date=date, samples=[], costs=[0, 0, 0],
                                                     reductions=[peaks[name, seed, date] for name in controllers]))
                    day["samples"].append([
                        local.strftime("%H:%M"), float(demand), powers,
                        round(float(neural["ev_power_kw"]), 5), round(float(forest["ev_power_kw"]), 5),
                        *[round(float(row["p_grid_kw"]), 5) for row in records], float(mpc["p_limit_kw"])
                    ])
                    for i, row in enumerate(records):
                        day["costs"][i] += float(row["net_energy_cost_cad"])
                for i, name in enumerate(controllers):
                    recorded = next(float(row["net_energy_cost_cad"]) for row in metrics
                                    if row["controller"] == name and int(row["seed"]) == seed)
                    np.testing.assert_allclose(sum(day["costs"][i] for day in days.values()), recorded,
                                               atol=1e-8, rtol=0)
                if len(days) != metadata["days"] or any(len(day["samples"]) != 96 for day in days.values()):
                    raise ValueError(f"Incomplete days for seed {seed}.")
                weeks.append(dict(seed=seed, days=list(days.values())))
                print(f"Verified {reserve}% reserve, week starting {start.date()}.", flush=True)
            data[reserve] = dict(summary=summary, weeks=weeks)
    finally:
        if env is not None:
            env.close()
    output = PROJECT.parent / "website/assets/soc-sweep.js"
    output.write_text("window.socSweep = " + json.dumps(data, separators=(",", ":")) + ";\n",
                      encoding="utf-8")


if __name__ == "__main__":
    export()
