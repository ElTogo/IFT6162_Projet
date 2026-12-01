# IFT6162 EV V2G

## A-M1 EV2Gym smoke test

The smoke test runs one seeded parking-lot episode with EV2Gym's built-in
`V2G_profit_max_loads` observation and `profit_maximization` reward. Every
charger receives zero at each step, so the episode tests the simulator loop
without requesting charging or discharging.

The 82-value observation is for the smoke test only. It includes future
simulator prices and subtracts an already negative PV value. AFAP reads
neither feature. Use decision-time prices and add EV2Gym's signed PV to
the load for net-load calculations.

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

AFAP writes one CSV per seed to `results/trajectories/` and an episode
summary to `results/metrics_afap.csv`. See the
[metrics schema](docs/metrics_schema.md) for units, aggregation rules,
and plotting commands.

## B-M2 dummy policy training

Run from the project folder in the `IFT6162` environment. The first
command installs the CPU build of PyTorch if needed.

```powershell
conda run -n IFT6162 python -s -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
conda run -n IFT6162 python -s src/train.py
```

Dummy mode uses synthetic, schema-shaped training pairs. It writes
`models/dummy_policy.pt` and `results/dummy_training_log.csv`, then reloads
the checkpoint and checks a predicted action. The model stores the
training-set normalization with its weights.

For MPC demonstrations, pass `--train data/train/mpc.npz --validation
data/val/mpc.npz`. The loader checks the shared feature and action
layout and rejects episode IDs or seeds shared across splits. Training
saves `models/policy_best.pt` and writes `results/train_summary.md`.

## B-T3 closed-loop policy smoke run

```powershell
conda run -n IFT6162 python -s src/run_policy.py --seed 121 --target-kw 70
```

The runner rejects training and validation seeds. It writes the full
trajectory to `results/trajectories/policy_smoke_seed_121.csv` and the
episode summary to `results/policy_smoke_summary.md`.

## MPC integration tests

To vary the size of a site with identical transformers, edit
`number_of_charging_stations` (total across the site) and
`number_of_transformers` in `configs/parking_lot.yaml`. With
`simulate_grid: False` and `charging_network_topology: None`, EV2Gym uses
`transformer.max_power` for each transformer and assigns chargers
round-robin. The MPC and AFAP comparison use the configured station count.

For two identical transformers with five chargers each, set
`number_of_transformers: 2` and `number_of_charging_stations: 10`, then run:

```powershell
python .\src\baselines.py --load-leveling 70
```

The 70 kW target applies to the whole site. MPC enforces each transformer’s
limits individually. Results go under `results/load_leveling/`.
Both baseline and MPC runners accept `--topology` for custom layouts.
See the [MPC audit](docs/mpc_audit.md) for the original design rationale.

Run from the project folder:

```powershell
conda run -n IFT6162 python -B -s -m unittest discover -s tests -v
```

The suite runs full EV2Gym episodes on the Hydro-Québec replay, compares
AFAP with load-leveling MPC, checks cost-mode solver diagnostics, and
trains and reloads a small policy from real teacher labels. Its plots,
datasets, and checkpoint are written to temporary folders.
## Hydro-Québec grid peak mode

The `grid_peak` teacher minimizes the largest forecast provincial demand plus
net fleet charging power over the remaining Québec calendar day, up to 96
intervals. The LP also penalizes EV departure shortfall and battery throughput.
Transformer constraints use the simulator's local loads and limits. The neural
policy learns the teacher's commands by imitation and uses the existing safety
filter.

From the project folder, download the historical export and run:

```powershell
curl.exe -fL "https://donnees.hydroquebec.com/api/explore/v2.1/catalog/datasets/historique-demande-electricite-quebec/exports/csv?delimiter=%2C" -o data/hydro_quebec_archive.csv
conda run -n IFT6162 python -s src/run_mpc.py --objective grid_peak --seed 123 --archive data/hydro_quebec_archive.csv
conda run -n IFT6162 python -s src/generate_dataset.py --archive data/hydro_quebec_archive.csv
conda run -n IFT6162 python -s src/train.py --train data/grid_peak/train/mpc.npz --validation data/grid_peak/val/mpc.npz
conda run -n IFT6162 python -s src/run_policy.py --seed 123 --archive data/hydro_quebec_archive.csv
conda run -n IFT6162 python -s src/run_policy.py --live
```

Archive labels use distinct date windows across train, validation, and test.
At each decision the forecast uses the previous 24-hour profile and fades the
latest deviation from that profile with a four-hour time constant. It uses
persistence when history is missing. The 299-feature
grid peak observation appends the number of valid steps before midnight and
96 MW offsets relative to the forecast maximum, padded with zeros. The legacy
202-feature model and data paths still work.

`--live` starts an EV2Gym simulation from one live snapshot. For a live control
loop, pass a fresh `HydroDemand.from_live()` to the grid peak policy's
`action_for_environment(env, hydro=...)` at each control interval. The
environment clock and charger state must reflect the control interval. The
feed loader rejects stale data. Archive reports in `results/grid_peak/`
compare the full-day provincial peak with and without the modeled fleet
contribution, using hourly provincial averages and zero fleet power outside the
episode. Positive `peak_reduction_kw` indicates a modeled reduction.

### Weekday commuter scenario

Add `--commute` to the grid peak MPC, dataset generator, or policy runner.
The scenario assumes one paid participant per port on weekdays. Vehicles
charge to 100% at home and use a uniformly sampled 1–20 kWh on the outbound
trip. Plug-in and departure times are sampled on the simulation time grid
from 07:00–09:00 and 15:00–18:00 Québec time, respectively. Each driver
requires at least 70% SoC at departure. The MPC honors this as a hard
constraint and protects energy already at the floor. The policy filters
discharge to preserve the floor and uses the MPC when an EV needs to
recover from below 70%. Participation assumes remuneration without
modeling a payment amount or billing.

```powershell
conda run -n IFT6162 python -s src/run_mpc.py --objective grid_peak --commute --seed 123 --archive data/hydro_quebec_archive.csv
conda run -n IFT6162 python -s src/generate_dataset.py --commute --archive data/hydro_quebec_archive.csv
conda run -n IFT6162 python -s src/train.py --train data/grid_peak_commute/train/mpc.npz --validation data/grid_peak_commute/val/mpc.npz
conda run -n IFT6162 python -s src/run_policy.py --commute --seed 123 --archive data/hydro_quebec_archive.csv
conda run -n IFT6162 python -s src/run_policy.py --commute --live
```

Commute data, checkpoints, and results use the `grid_peak_commute`
subdirectory. The commuter live simulation starts at 05:00 Québec time
on the snapshot date when the available feed covers that time.
