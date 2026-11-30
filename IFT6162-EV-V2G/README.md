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
