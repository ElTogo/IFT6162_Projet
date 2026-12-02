# A-T2 Hydro-Québec MPC demonstrations

Dataset version: `hydro-quebec-load-leveling-h96-v1`.

These demonstrations imitate the **load-leveling** teacher at a fixed
parking-lot transformer target per episode. Even seeds use 55 kW to
exercise discharge. Odd seeds use 70 kW to retain the original baseline
target. The separate A-T1 cost smoke test
uses the paper's energy-cost principle with current buy and sell tariffs
held constant across the horizon. Its two extra tariff inputs are specific
to that experiment. The demonstrations use the shared 202-feature B-M1
interface and the existing 10-output MLP.

## Scenario and label generation

- Scenarios `hydro_quebec_55kw` and `hydro_quebec_70kw` use the same
  [parking_lot.yaml](../configs/parking_lot.yaml)
  and [28 historical demand readings](hydro_quebec_demand.csv). EV2Gym
  simulates 10 chargers, one transformer, and 112 intervals of 15 minutes.
  Hydro-Québec's hourly provincial demand shapes the local background load
  while preserving its mean. EV seeds vary the EV sessions. All splits
  share the same historical background trace.
- The teacher replans with HiGHS over up to 96 steps and applies only the
  first normalized action. It sees connected EVs, communicated deadlines and
  targets, current net background load, and transformer limits available at
  decision time. Background load is held constant in its prediction.
- The LP uses linear battery dynamics with unit efficiency, signed charger
  power bounds, hard predicted transformer bounds, and a penalized departure
  shortfall. For a departure beyond the horizon, it uses a terminal energy
  target based on the remaining charging time. EV2Gym still applies its own
  efficiency and taper, so simulator departure shortfall can differ from
  the prediction. Battery degradation is outside the optimization objective.
- Idle rows are valid zero-action labels when no EV is connected and current
  background power is within limits. A solver failure stops generation
  before writing any splits. The smoke runner logs the failure and applies
  an idle fallback for that interval.

## Files and splits

| File | Seeds | Episodes | Rows |
|---|---|---:|---:|
| [Training](train/mpc.npz) | 100–116 | 17 | 1,904 |
| [Validation](val/mpc.npz) | 117–119 | 3 | 336 |
| [Test](test/mpc.npz) | 120–123 | 4 | 448 |

Each row contains `obs` (202 float32 features), `action_mpc` (10 float32
actions), `episode_id`, `seed`, `time_index` (zero-based),
`scenario_id`, and `teacher_runtime_s` (wall-clock seconds for the
teacher call, including formulation and solve). See the
[feature schema](../docs/feature_schema.md) for field order and units.
Actions lie in [-1, 1]. Positive charges, negative discharges, and idle
or disconnected ports receive zero. Episode ID and timestep together
identify a record. Identical input/action values can legitimately occur
across seeds, especially before the first arrival.

## Reproduce in IFT6162

Run from the project folder. The training command starts the separate
B-T1 milestone and only reads the training and validation splits.

```powershell
conda run -n IFT6162 python -s src/run_mpc.py
conda run -n IFT6162 python -s src/generate_dataset.py
conda run -n IFT6162 python -s src/train.py --train data/train/mpc.npz --validation data/val/mpc.npz
```
