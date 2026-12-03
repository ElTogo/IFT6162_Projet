"""Export measured trajectories for the home peak-minimization sweep."""

import csv
import json
from argparse import ArgumentParser
from datetime import datetime
from math import isclose
from pathlib import Path

from currency import CAD_PER_EUR
from environment import PROJECT, RESULTS
from hydro_demand import QUEBEC


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_peak_week(reserve):
    """Read the matched held-out replay for one peak-minimization reserve."""
    home = RESULTS / f"grid_peak_home_20_7d_{reserve}soc"
    mpc = RESULTS / f"consecutive_home_{reserve}soc/mpc_trajectory.csv"
    trajectories = home / "trajectories"
    traces = [
        read_rows(mpc),
        read_rows(trajectories / "policy_smoke_seed_123.csv"),
        read_rows(trajectories / "random_forest_smoke_seed_123.csv"),
    ]
    days = {}
    daily_powers = {}
    for mpc_row, neural, forest in zip(*traces, strict=True):
        rows = (mpc_row, neural, forest)
        stamp, demand = mpc_row["quebec_interval"], mpc_row["quebec_demand_mw"]
        if any((row["quebec_interval"], row["quebec_demand_mw"], row["seed"]) != (stamp, demand, "123")
               for row in rows):
            raise ValueError("Reference trajectories must share intervals, demand and seed 123.")
        local = datetime.fromisoformat(stamp).astimezone(QUEBEC)
        date = local.date().isoformat()
        day = days.setdefault(date, dict(date=date, samples=[], costs=[0, 0, 0]))
        powers = json.loads(mpc_row["station_power_kw"])
        if len(powers) != 20:
            raise ValueError("The sweep requires 20 charging stations.")
        fleet_powers = [float(row["ev_power_kw"]) for row in rows]
        if not isclose(sum(powers), fleet_powers[0], abs_tol=1e-6, rel_tol=0):
            raise ValueError("MPC station powers must sum to the recorded fleet power.")
        daily_powers.setdefault(date, []).append([float(demand), *fleet_powers])
        day["samples"].append([local.strftime("%H:%M"), float(demand), [round(value, 5) for value in powers],
                               round(fleet_powers[1], 5), round(fleet_powers[2], 5),
                               *[round(float(row["p_grid_kw"]), 5) for row in rows], float(mpc_row["p_limit_kw"])])
        for index, row in enumerate(rows):
            if "net_energy_cost_cad" in row:
                day["costs"][index] += float(row["net_energy_cost_cad"])
            else:
                day["costs"][index] += CAD_PER_EUR * float(row["net_energy_cost_eur"])
    if len(days) != 7 or any(len(day["samples"]) != 96 for day in days.values()):
        raise ValueError("The reference replay must contain seven full days.")
    summaries = [[0, 0, 0.0] for _ in traces]
    for day in days.values():
        powers = daily_powers[day["date"]]
        original = max(row[0] for row in powers)
        day["reductions"] = [
            1000 * (original - max(row[0] + row[index] / 1000 for row in powers))
            for index in (1, 2, 3)
        ]
        for index, reduction in enumerate(day["reductions"]):
            summary = summaries[index]
            summary[0] += int(reduction > 1e-5)
            summary[1] += int(reduction < -1e-5)
            summary[2] += day["costs"][index]
    return dict(summary=summaries, weeks=[dict(seed=123, days=list(days.values()))])


def export_peak_sweep(output):
    data = {str(reserve): load_peak_week(reserve) for reserve in (50, 60, 70, 80)}
    output.write_text("window.peakSweep = " + json.dumps(data, separators=(",", ":")) + ";\n",
                      encoding="utf-8")
    print("Exported four peak-minimization reserves.", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT.parent / "website/assets/peak-sweep.js")
    export_peak_sweep(parser.parse_args().output)
