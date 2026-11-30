# B-M3 trajectory and metrics schema

Use one UTF-8 CSV per episode. Keep controller comparisons paired by
`scenario` and `seed`. A scenario identifies the background load profile
and constraint setup. Use distinct labels for future stress variants.
Current labels are `parking_lot` for the standard EV2Gym setup and
`hydro_quebec` for the scaled Hydro-Québec demand replay.

## Per-step trajectory

| Columns | Meaning and units |
|---|---|
| `controller`, `seed`, `scenario` | Controller name, simulator seed, scenario label |
| `step`, `sample_period_minutes` | Consecutive zero-based step and interval length in minutes |
| `actions`, `ev_soc` | JSON arrays in charger order. Actions are normalized requests in [-1, 1]. SoC is measured before the action, as a fraction, with `null` for an empty slot. |
| `p_grid_kw`, `p_limit_kw`, `ev_power_kw` | Realized net transformer import, active transformer upper bound, and net EV power, in kW |
| `target_kw`, `deviation_kw` | Optional grid tracking target and absolute error, in kW |
| `buy_price_eur_per_kwh`, `sell_price_eur_per_kwh` | Simulator EV energy tariffs in EUR/kWh |
| `ev_import_kwh`, `ev_export_kwh` | Positive gross energies summed across EV chargers separately, in kWh per step |
| `net_energy_cost_eur` | Buy tariff times gross import minus sell tariff times gross export, in EUR. Covers EV energy only. |
| `reward`, `overload_kwh` | Simulator reward and positive upper-limit excess times interval duration in hours |
| `departures` | JSON array of objects with `station`, `arrival_step`, `satisfaction` in [0, 1], and physical `shortfall_kwh`. Use `[]` for an observed step with no departures and a blank cell for unavailable data. |
| `evs_parked`, `terminated`, `truncated` | Number parked after the step and episode end flags |
| `runtime_s` | Wall-clock controller decision seconds, including input encoding and action postprocessing inside the timed call. Excludes simulator stepping and CSV writing. |
| `battery_degradation` | EV2Gym's aggregate modeled capacity-loss score, recorded only on the terminating row when available. |

## Per-episode summary

| Columns | Aggregation and denominator |
|---|---|
| `controller`, `seed`, `scenario` | Episode identity |
| `complete`, `steps`, `sample_period_minutes` | True when the last row reports normal termination, number of logged steps, and minutes per step |
| `target_kw`, `mean_deviation_kw` | Fixed tracking target and mean absolute grid error over all logged steps |
| `peak_grid_kw`, `grid_std_kw` | Maximum net import and population standard deviation over all logged steps |
| `transformer_overload_kwh`, `overload_steps`, `overload_minutes` | Sum of `max(0, grid power - upper bound)` times interval hours, count of strictly positive excess steps, and count times interval minutes. Covers import violations. |
| `departures`, `mean_departure_satisfaction`, `departure_target_met_pct` | Number of logged departures, average score per departing EV, and percent of departing EVs with score 1 under EV2Gym's target rule. The mean and percentage are unavailable if no EV departed. |
| `total_departure_shortfall_kwh` | Sum of positive requested-minus-delivered energy over all logged departures |
| `net_energy_cost_eur`, `energy_charged_kwh`, `energy_discharged_kwh`, `total_reward` | Sums of the step cost, gross import, gross export, and reward |
| `battery_degradation` | Terminal simulator value. It is aggregated across EVs and is neither a kWh quantity nor a fleet-average percentage. |
| `mean_decision_ms`, `max_decision_ms` | Mean and maximum decision time over all logged steps, in milliseconds |
| `missing_metrics` | Semicolon-delimited names of unavailable metrics. The corresponding CSV cells are blank. Zero denotes a measured zero. |

Compute aggregate comparisons from complete episodes. If a required
measurement is missing on any step, the associated aggregate is unavailable.
For example, historical trajectories omit terminal degradation even when
their separate simulator summary contains it.

## Reproduce the AFAP sample

From the project folder:

```powershell
conda run -n IFT6162 python -s src/plot_results.py results/trajectories/afap_seed_43.csv --scenario parking_lot --minutes 15 --output results/figures/b_m3_sample
```

The scenario and interval arguments supply metadata for this legacy
trajectory. New logs include both fields. Pass multiple trajectories to
compare cost and departure satisfaction in the same summary plot. Each
trajectory also gets its own power, SoC, and decision-latency plot. SoC
points are grouped by charger slot. The plot leaves points unconnected so
that successive EVs at the same slot do not look like one battery history.
