"""Replay consecutive Hydro-Québec demand days and export the station traces."""

import json
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

from environment import PROJECT, RESULTS, make_environment
from hydro_demand import HydroDemand, QUEBEC
from metrics import quebec_peaks, write_csv
from run_mpc import rollout


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PROJECT / "data/hydro_quebec_archive.csv")
    parser.add_argument("--days", type=int, default=7, help="Total consecutive calendar days.")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--stations", type=int, default=20)
    parser.add_argument("--website-asset", type=Path, default=PROJECT.parent / "website/assets/week.js",
                        help="Export path, such as assets/week.js in a gh-pages checkout.")
    args = parser.parse_args()
    if min(args.days, args.stations) < 1 or args.seed < 0:
        parser.error("Use positive days and stations, and a nonnegative seed.")
    hydro = HydroDemand.from_archive(args.archive.resolve())
    asset = args.website_asset.resolve()
    start = hydro.consecutive_start(args.days, args.seed)
    print(f"Selected {start.date()} for {args.days} consecutive days.", flush=True)
    env = make_environment(args.seed, start=start, stations=args.stations, days=args.days)
    try:
        rows = [row for _, _, row in rollout(env, args.seed, "grid_peak", hydro=hydro,
                                             commute=True, station_trace=True)]
    finally:
        env.close()
    directory = RESULTS / "consecutive_commute"
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / "mpc_trajectory.csv", rows)
    peaks = quebec_peaks(rows, hydro)
    if len(peaks) != args.days:
        raise RuntimeError("Some calendar days are missing demand data.")
    write_csv(directory / "mpc_daily_peaks.csv", peaks)
    failures = sum(row["status"] not in ("idle", "optimal") for row in rows)
    if failures:
        raise RuntimeError(f"{failures} failed MPC steps. See {directory / 'mpc_trajectory.csv'}.")
    data = dict(seed=args.seed, days=args.days, stations=args.stations, rows=[
        [datetime.fromisoformat(row["quebec_interval"]).astimezone(QUEBEC).strftime("%Y-%m-%d %H:%M"),
         row["quebec_demand_mw"], [round(power, 5) for power in json.loads(row["station_power_kw"])]]
        for row in rows
    ])
    asset.parent.mkdir(parents=True, exist_ok=True)
    asset.write_text("window.commuteWeek = " + json.dumps(data, separators=(",", ":")) + ";\n",
                     encoding="utf-8")
    print(f"Wrote {len(rows)} intervals for {len(peaks)} consecutive days.")


if __name__ == "__main__":
    main()
