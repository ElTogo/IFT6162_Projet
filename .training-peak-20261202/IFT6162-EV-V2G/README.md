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
trip. Plug-in and departure times are sampled independently from normal
distributions centered at 08:00 and 17:00 Québec time, each with a one-hour
standard deviation. Times are rounded to the nearest simulation step.
Draws are resampled when they fall outside the workday or episode, or
when departure is no later than arrival. Each driver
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

### Perfect-forecast benchmark

After generating the commuter split, replay the held-out dates and seeds
with both demand forecasts:

```powershell
conda run -n IFT6162 python -s src/benchmark_commute.py --archive data/hydro_quebec_archive.csv
```

The benchmark uses archived hourly averages as perfect demand observations.
Both runs use the same rolling MPC, revealed EV arrivals, transformer limits,
and 70% departure floor. The output is
`results/grid_peak_commute/perfect_forecast_benchmark.csv`. For each baseline
peak hour it reports full-hour occupancy, the minimum connected EV count,
the minimum sum of their discharge ratings, the minimum realized net export,
and departure shortfall. The rating bound uses connected vehicle and charger
power limits. Battery energy and transformer limits can reduce actual
sustainable export. Positive net export means the fleet supplied the grid.

To repeat with 20 one-port stations on the same 100 kW transformer, generate
and train a 20-action model and include it in the held-out benchmark:

```powershell
conda run -n IFT6162 python -s src/generate_dataset.py --commute --stations 20 --archive data/hydro_quebec_archive.csv
conda run -n IFT6162 python -s src/train.py --train data/grid_peak_commute_20/train/mpc.npz --validation data/grid_peak_commute_20/val/mpc.npz
conda run -n IFT6162 python -s src/benchmark_commute.py --stations 20 --with-policy --archive data/hydro_quebec_archive.csv
```

## Consecutive commuter replay

For one continuous commuter replay, use `replay_week.py`. It samples a
single eligible Québec start date using the seed and runs seven consecutive
calendar days by default. Weekends retain demand and have no workplace
arrivals. The archive sample must have complete hourly readings, including
the previous day for the causal forecast. The simulator uses fixed-duration
days, so windows that cross a daylight-saving transition are excluded.

```powershell
conda run -n IFT6162 python -s src/replay_week.py --days 7 --seed 123 --stations 20
```

The run writes a trajectory and daily peaks in `results/consecutive_commute/`
and refreshes `../website/assets/week.js`. The website accepts any integer
from zero to the simulated fleet size. It adds the measured net power of
that many recorded stations to the archived provincial demand, without
rerunning MPC for each count. Pass `--website-asset` to write directly to
`assets/week.js` in a separate `gh-pages` checkout.

## Home charging replay

```powershell
conda run -n IFT6162 python -s src/replay_week.py --scenario home
```

All EVs are plugged in at 100% at the start. Each EV independently has a
70% chance of leaving on a weekday. Departure and return times are sampled
around 09:00 and 17:00 Québec time, with a one-hour standard deviation.
EVs that skip the trip stay connected around the clock. All EVs stay home
on weekends.

A return starts a new session at full capacity less a sampled 1–20 kWh.
For small batteries the draw is limited to the energy above the reserve,
so an EV can never reconnect below it. The model enforces a 60% minimum
while connected and at unplugging, with a 0.01 percentage-point numerical
margin. The exact return time and
return energy are unavailable to MPC before arrival.

Home outputs go to `results/consecutive_home/`. Use `--website-asset` to
export a home trace explicitly.

To generate home MPC labels, train the separate 20-action policy, and
evaluate it on the held-out week:

```powershell
conda run -n IFT6162 python -s src/generate_dataset.py --home --archive data/hydro_quebec_archive.csv
conda run -n IFT6162 python -s src/train.py --train data/grid_peak_home_20_7d/train/mpc.npz --validation data/grid_peak_home_20_7d/val/mpc.npz
conda run -n IFT6162 python -s src/run_policy.py --home --archive data/hydro_quebec_archive.csv
```

The default splits use two training weeks and one week each for validation
and test, with separate dates, forecast histories, and EV seeds. The
checkpoint is in `models/grid_peak_home_20_7d/`. The policy uses the same
instantaneous safety filter as the commuter policy, with the home reserve
from each vehicle's observation and simulator state.

### Random forest comparison

The multi-output random forest learns one action per charger from the same
MPC labels as the MLP. The trainer checks the dataset hashes against the
neural checkpoint metadata and selects the forest depth on validation
action MSE. Both controllers share the observation encoder, safety filter,
and departure recovery MPC. The neural policy remains the default.

```powershell
conda run -n IFT6162 python -s src/train_forest.py
conda run -n IFT6162 python -s src/run_policy.py --home --archive data/hydro_quebec_archive.csv --controller both
```

Use `--controller forest` for a forest-only run. The comparison saves
episode metrics and daily peak results in
`results/grid_peak_home_20_7d/`, with separate trajectories for each
controller. Positive peak reduction means lower provincial demand.
The forest checkpoint uses joblib. Load checkpoints only from trusted
sources and use the scikit-learn version saved in its metadata.

### Daily peak target experiment

```powershell
conda run -n IFT6162 python -s src/daily_experiment.py --target-kw 1
conda run -n IFT6162 python -s src/daily_experiment.py --target-kw 1 --hedge-kw 1.25
```

Use `--oracle-only` to run only the week of February 9, 2019. The hindsight
optimizer knows the actual archive trace, all plug-in sessions and all
transformer headroom. It maximizes the number of days at target, then
minimizes increases and uses throughput as a tie breaker. Its unit-efficiency
battery model is a feasibility bound for the scheduling formulation.

The causal controller uses the published readings available at each decision
and past demand profiles. Its rolling 24-hour plan carries separate targets
across midnight and keeps a record of the observed peak so far. The learned
models receive the causal observation and give extra training weight to
hours close to each training day's actual peak. Checkpoints are selected
separately for the forest and neural policy by closed-loop validation
target days, with safety first and peak increases as tie breakers.

The experiment saves the checkpoints under `models/daily_peak_home/` and
separate hindsight, validation, and fresh test reports under
`results/daily_peak_home/`. It leaves the previous home models available.
The second command adds a soft preference for 1.25 kW of continuous net
export to hedge errors in peak timing. It writes to the corresponding
`daily_peak_home_hedged` directories. The transformer and battery
constraints take precedence over that preference.
Use `--min-soc 50`, `60`, `70`, or `80` to train a separate pair
of policies. The neural model uses two 256-unit hidden layers. For example,
`--hedge-kw 1.25 --min-soc 60` writes to
`models/daily_peak_home_hedged_60soc_mlp256/` and the equivalent results folder.
The reserve also caps trip energy for small batteries so returning EVs
always reconnect above the specified minimum.
Add `--evaluate-only` to replay the saved checkpoints with the same
configuration and archive dates without training them again.

Energy prices and costs are reported in CAD. The bundled euro tariffs
are converted at a fixed CAD 1.5782 per EUR, the
[Bank of Canada 2025 annual average](https://www.bankofcanada.ca/rates/exchange/annual-average-exchange-rates/).
These values are converted simulator prices, not Québec retail tariffs.

## Frozen course evaluation

After generating the 20-port commuter dataset and training its checkpoint,
run the three deployable controllers on the recorded held-out split:

```powershell
conda run -n IFT6162 python -s src/evaluate_final.py --archive data/hydro_quebec_archive.csv
```

The command writes per-controller metrics, per-step trajectories, a frozen
configuration manifest and the data asset consumed by `../website/index.html`.
The archive CSV is available from the Hydro-Québec export above. The
perfect-demand benchmark is kept outside the deployable comparison.
