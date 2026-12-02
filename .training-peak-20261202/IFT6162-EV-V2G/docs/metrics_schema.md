# B-M3 trajectory and metrics schema

Use one UTF-8 CSV per episode. Pair controllers by scenario, seed,
topology, and tracking target where applicable. A scenario identifies the
background load profile and constraint setup. Use distinct labels for
future stress variants.
Current labels are `parking_lot` for the standard EV2Gym setup and
`hydro_quebec` for the scaled Hydro-Québec demand replay.

## Per-step trajectory

| Columns | Meaning and units |
|---|---|
| `controller`, `seed`, `scenario` | Controller name, simulator seed, scenario label |
| `step`, `sample_period_minutes` | Consecutive zero-based step and interval length in minutes |
| `actions`, `ev_soc` | JSON arrays in charger order. Actions are normalized requests in [-1, 1]. SoC is measured before the action, as a fraction, with `null` for an empty slot. |
| `p_grid_kw`, `p_limit_kw`, `ev_power_kw` | Site-wide sum of realized net transformer power, sum of active transformer import limits, and net EV power, in kW |
| `transformer_power_kw`, `transformer_import_limit_kw`, `transformer_export_limit_kw` | JSON arrays in simulator transformer order, in kW. Negative grid power means net export. |
| `target_kw`, `deviation_kw` | Optional grid tracking target and absolute error, in kW |
| `buy_price_cad_per_kwh`, `sell_price_cad_per_kwh` | Simulator EV energy tariffs converted to CAD/kWh |
| `ev_import_kwh`, `ev_export_kwh` | Positive gross energies summed across EV chargers separately, in kWh per step |
| `net_energy_cost_cad` | Buy tariff times gross import minus sell tariff times gross export, in CAD. Covers EV energy only. |
| `reward`, `overload_kwh` | Simulator reward and the sum of positive import excesses across transformers times interval duration in hours |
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
| `transformer_overload_kwh`, `overload_steps`, `overload_minutes` | Total step overload energy, number of steps with at least one transformer over its import limit, and that count times interval minutes. A step counts once even if multiple transformers are overloaded. |
| `departures`, `mean_departure_satisfaction`, `departure_target_met_pct` | Number of logged departures, average score per departing EV, and percent of departing EVs with score 1 under EV2Gym's target rule. The mean and percentage are unavailable if no EV departed. |
| `total_departure_shortfall_kwh` | Sum of positive requested-minus-delivered energy over all logged departures |
| `net_energy_cost_cad`, `energy_charged_kwh`, `energy_discharged_kwh`, `total_reward` | Sums of the step cost, gross import, gross export, and simulator reward. Reward is a composite score, not a billed amount. |
| `battery_degradation` | Terminal simulator value. It is aggregated across EVs and is neither a kWh quantity nor a fleet-average percentage. |
| `mean_decision_ms`, `max_decision_ms` | Mean and maximum decision time over all logged steps, in milliseconds |
| `missing_metrics` | Semicolon-delimited names of unavailable metrics. The corresponding CSV cells are blank. Zero denotes a measured zero. |

Compute aggregate comparisons from complete episodes. If a required
measurement is missing on any step, the associated aggregate is unavailable
unless it can be reconstructed from the logged fields. Overload energy can
be reconstructed from individual transformer power and limits. Legacy
single-transformer files can use the site power and limit.
For example, historical trajectories omit terminal degradation even when
their separate simulator summary contains it.

AFAP, the MPC comparison, and the standalone MPC teacher use the same
step logger. The standalone MPC also writes `mpc_metrics.csv` and retains
solver diagnostics in `mpc_runtime.csv`. Its `teacher_runtime_s` is the
teacher call alone. The shared `runtime_s` includes feature encoding.
Its `scenario_id` preserves the target-specific label used by the
demonstration dataset.

For neural policy rollouts, call `policy.action_for_environment(env, target_kw)`
before `record_step`. Send the returned action to `record_step` and merge the
returned diagnostics into that CSV row. The fields are `raw_action` and
`filtered_action` (JSON arrays in charger order), `filter_intervened`
(boolean), and `filter_unresolved_transformers` (JSON array of zero-based
transformer indices whose estimated power is still outside its limits).
The filter scales charging proportionally for an import violation and
discharging proportionally for an export violation. It uses current
background demand and commanded kW. Compare the resulting dispatch
against the realized transformer measurements in the same row.
The standalone policy runner also records `observation`, the JSON array of
features passed to inference before normalization, in the shared feature order.

## Plot a saved episode

From the project folder:

```powershell
conda run -n IFT6162 python -s src/plot_results.py results/trajectories/policy_smoke_seed_121.csv --output results/figures/policy_smoke
```

For older trajectories without scenario and interval metadata, pass
`--scenario` and `--minutes`. Pass multiple trajectories to
compare cost and departure satisfaction in the same summary plot. Each
trajectory also gets its own power, SoC, and decision-latency plot. SoC
points are grouped by charger slot. The plot leaves points unconnected so
that successive EVs at the same slot do not look like one battery history.
