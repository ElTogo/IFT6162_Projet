# IFT6162 EV V2G

## A-M1 EV2Gym smoke test

The smoke test runs one seeded parking-lot episode with EV2Gym's built-in
`V2G_profit_max_loads` observation and `profit_maximization` reward. Every
charger receives zero at each step, so the episode tests the simulator loop
without requesting charging or discharging.

Run these commands from this project folder. The install uses the sibling
`EV2Gym` checkout at commit `55ef368c25a58476a9eeaed5111f112a63a38ca8`
and assumes the `IFT6162` Conda environment has Python 3.12 and pip.

```powershell
conda run -n IFT6162 python -s -m pip install -r requirements.txt
conda run -n IFT6162 python -s src/environment.py
```

The script reads `configs/parking_lot.yaml` and writes
`results/environment_info.txt` and `results/smoke_test_trajectory.csv`.
The trajectory has one row per simulation interval and records reward,
aggregate EV charger power, parked EV count after the step, and the episode
end flags.

The parking-lot YAML comes from the
[official EV2Gym example](https://github.com/StavrosOrf/EV2Gym/blob/55ef368c25a58476a9eeaed5111f112a63a38ca8/ev2gym/example_config_files/V2GProfitPlusLoads.yaml).
The project copy uses 10 charging stations, a fixed date, and transformer seed 42.

## A-M2 AFAP baseline

```powershell
conda run -n IFT6162 python -s src/baselines.py
```

The script uses the A-M1 config and EV seeds 42 and 43. EV2Gym's AFAP sends
`+1` to every port. EV2Gym ignores requests on empty ports. The script
passes through the action unchanged, including when the transformer exceeds
its limit.

Each CSV in `results/trajectories/` has one row per zero-based `step`.
`actions` records the requested action and `ev_soc` records pre-action SoC.
Both are JSON lists in port order. SoC is a
fraction, with `null` for an empty port. Each entry in `departures` contains
the station index, arrival step, and EV2Gym satisfaction score. A score of
1 means that EV2Gym counted the requested target as met, using its
0.001 kWh tolerance.

`p_grid_kw` includes EVs, inflexible load, and PV. `p_limit_kw` is the
transformer's active upper limit for the interval. The summary adds
`max(0, p_grid_kw - p_limit_kw) × 0.25 h` across steps. The charging price
is in EUR/kWh. Energy cost covers EV charging, with EV2Gym's signed profit
negated in the summary. Controller timing in `runtime_s` excludes the
simulator step and varies across runs.

`results/metrics_afap.csv` has one row per seed, including overload, mean
departure satisfaction, percent of targets met, and EV2Gym episode totals.
