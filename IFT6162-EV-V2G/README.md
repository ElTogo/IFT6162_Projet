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

To compare MPC with AFAP on two transformers, run from the project directory:

```powershell
python .\src\baselines.py --load-leveling 70 --topology .\configs\two_transformers.json
```

The topology assigns five chargers to each 100 kW transformer. The 70 kW
target applies to the whole site. MPC enforces each transformer's limits
individually, and trajectory logs include individual power and limits.
Results go under `results/load_leveling/two_transformers/`. The same
`--topology` option is available on `src/run_mpc.py`.

Run from the project folder:

```powershell
conda run -n IFT6162 python -B -s -m unittest discover -s tests -v
```

The suite runs full EV2Gym episodes on the Hydro-Québec replay, compares
AFAP with load-leveling MPC, checks cost-mode solver diagnostics, and
trains and reloads a small policy from real teacher labels. Its plots,
datasets, and checkpoint are written to temporary folders.
