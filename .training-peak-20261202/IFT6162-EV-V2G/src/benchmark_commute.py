"""Compare causal and perfect-forecast MPC on held-out commuter episodes."""

import json
from argparse import ArgumentParser
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from commute import commute_directory
from environment import PROJECT, RESULTS, make_environment
from hydro_demand import HydroDemand, QUEBEC, utc_time
from metrics import quebec_peaks, write_csv
from observations import SLOT_WIDTH, SLOTS
from policy import load_policy
from run_mpc import rollout
from run_policy import rollout as policy_rollout


def benchmark_episode(env, seed, hydro, mode, policy):
    if mode == "policy":
        rows = policy_rollout(env, policy, seed, 70, hydro=hydro, commute=True)
        episode = [(np.asarray(json.loads(row["observation"])), None, row) for row in rows]
    else:
        episode = list(rollout(env, seed, "grid_peak", hydro=hydro, commute=True,
                               perfect_forecast=mode == "perfect"))
    rows = [row for _, _, row in episode]
    departures = [ev for row in rows for ev in json.loads(row["departures"])]
    failures = sum(row["status"] not in ("optimal", "idle") for row in rows) if mode != "policy" else None
    slot_end = len(env.charging_stations) * SLOT_WIDTH
    max_occupied = max(int(np.count_nonzero(obs[:slot_end:SLOT_WIDTH])) for obs, _, _ in episode)
    return episode, rows, dict(departures=len(departures), max_occupied=max_occupied,
                               failed_solves=failures,
                               recovery_intervals=sum(row.get("departure_recovery_mpc", False) for row in rows),
                               overload_kwh=sum(row["overload_kwh"] for row in rows),
                               departure_shortfall_kwh=sum(ev["shortfall_kwh"] for ev in departures))


def peak_hour_details(env, episode, hydro, date, baseline):
    day = datetime.fromisoformat(date).replace(tzinfo=QUEBEC)
    midnight = utc_time(day + timedelta(days=1))
    interval = timedelta(minutes=env.timescale)
    by_time = {datetime.fromisoformat(row["quebec_interval"]): (obs, row)
               for obs, _, row in episode}
    hour = utc_time(day)
    while hour < midnight:
        if hydro.realized(hour) == baseline:
            plugged, export, net = [], [], []
            for step in range(timedelta(hours=1) // interval):
                obs_row = by_time.get(hour + step * interval)
                if obs_row is None:
                    plugged.append(set())
                    export.append(0)
                    net.append(0)
                    continue
                obs, row = obs_row
                slots = obs[:len(env.charging_stations) * SLOT_WIDTH].reshape(-1, SLOT_WIDTH)
                active = np.flatnonzero(slots[:, 0])
                plugged.append(set(active.tolist()))
                export.append(float(slots[active, 7].sum()))
                net.append(-float(row["ev_power_kw"]))
            yield dict(peak_hour=hour.astimezone(QUEBEC).isoformat(),
                       vehicles_connected_full_hour=len(set.intersection(*plugged)),
                       min_connected_vehicles=min(map(len, plugged)),
                       sustained_rated_export_bound_kw=min(export),
                       min_replayed_net_export_kw=min(net))
        hour += timedelta(hours=1)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--test-split", type=Path)
    parser.add_argument("--stations", type=int, default=SLOTS)
    parser.add_argument("--with-policy", action="store_true", help="Replay the matching neural checkpoint.")
    args = parser.parse_args()
    if args.stations < 1:
        parser.error("Station count must be positive.")
    folder = commute_directory(args.stations)
    hydro = HydroDemand.from_archive(args.archive.resolve())
    with np.load(args.test_split or PROJECT / "data" / folder / "test/mpc.npz") as split:
        if split["action_mpc"].shape[1] != args.stations:
            parser.error("The test split does not match the station count.")
        cases = sorted(set(zip(split["seed"].tolist(), split["scenario_id"].tolist())))
    if not cases or any(not scenario.startswith("hydro_quebec_grid_peak_commute_")
                        for _, scenario in cases):
        parser.error("Provide a held-out commuter MPC split.")
    starts = [(seed, datetime.fromisoformat(scenario.rsplit("_", 1)[-1]).replace(hour=5))
              for seed, scenario in cases]
    policy = None
    if args.with_policy:
        torch.set_num_threads(1)
        policy = load_policy(PROJECT / "models" / folder / "policy_best.pt")
    modes = ("causal", "perfect", "policy") if args.with_policy else ("causal", "perfect")
    env = make_environment(starts[0][0], start=starts[0][1], stations=args.stations)
    report = []
    try:
        for seed, start in starts:
            for mode in modes:
                env.sim_starting_date = start
                episode, rows, checks = benchmark_episode(env, seed, hydro, mode, policy)
                for peak in quebec_peaks(rows, hydro):
                    details = peak_hour_details(env, episode, hydro, peak["quebec_date"],
                                                peak["baseline_peak_mw"])
                    for detail in details:
                        report.append(dict(seed=seed, forecast=mode,
                                           **peak, **detail, **checks))
    finally:
        env.close()
    if not report:
        raise RuntimeError("The replay produced no complete provincial demand days.")
    output = RESULTS / folder / "perfect_forecast_benchmark.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, report)
    print(f"Compared {len(starts)} matched episodes. Report: {output}")


if __name__ == "__main__":
    main()
