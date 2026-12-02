# A-M3 MPC reference audit

Historical design reference. The current experiment uses a 96-step horizon.

**Decision:** Use a reduced-horizon, observation-limited teacher with SciPy 1.13.1 and HiGHS. Label the upstream eMPC and OCMF as rolling-horizon privileged-information oracles because they use future EV data. EV2Gym's full-episode oracle also uses realized grid inputs. Use these only for comparisons explicitly labeled as privileged-information results.

## Dependencies

- Audited [MPC-G2V-V2G at `58f9d79`](https://github.com/CesarDiazLondono/MPC-G2V-V2G/tree/58f9d79e7185aed6598894c184075012249aa838) from a temporary checkout. `eMPC.py` imports NumPy, `gurobipy`, and the installed `ev2gym.baselines.mpc.mpc.MPC`. `ocmf_mpc.py` imports NumPy, `gurobipy`, and the repository's own `mpc.MPC`, which imports Matplotlib. Use the actual filename `ocmf_mpc.py`; the README spells the import `occf_mpc`.
- The `IFT6162` environment has Python 3.12.16, EV2Gym 2.0.0 from checkout `55ef368`, `gurobipy` 14.0.0, and SciPy 1.13.1. The paper used Gurobi 11 for its timing experiments. The reference V2G formulations use binary variables to choose between charging and discharging. [Díaz-Londoño et al., §§5 and 5.6](https://doi.org/10.1016/j.epsr.2025.112082)

## Laptop smoke test

Used a temporary copy of `configs/parking_lot.yaml` with two bidirectional chargers, one transformer, 15-minute steps and seed 42. Loaded the upstream `eMPC_V2G` class with the installed EV2Gym base class. After resetting, applied zero actions until step 18, when the first EV connected. Then called `get_action(env)` once with a four-step horizon and applied its returned action successfully.

| Check | Result |
|---|---|
| Gurobi license | Restricted, non-production. A one-variable LP returned optimal status 2. |
| eMPC construction | 0.29 ms |
| eMPC `get_action` wall time | 77.40 ms, including model construction and solve, excluding simulation |
| Gurobi optimizer time reported by eMPC | 3.00 ms |
| Normalized action | `[0.0, -0.06513851]`, accepted by EV2Gym |
| SciPy/HiGHS probe | A standalone one-EV, four-interval signed-power LP solved optimally in 3.83 ms. |

These are compatibility checks using single cold measurements. The eMPC and HiGHS timings come from different problems and cannot establish a speedup or predict full-size performance. OCMF performance remains unmeasured. To reproduce the import setup, run Python in `IFT6162` and place the temporary reference checkout first on `sys.path`. This lets OCMF's `from mpc import MPC` resolve to the upstream base instead of the project's `src/mpc.py`.

## Information at decision time

`get_action(env)` receives the entire simulator. Its effective inputs include arrays cached during construction, even when the action call only reads `env.current_step` directly.

| Input traced in source | Reference access | Teacher input |
|---|---|---|
| Current step, interval length, episode length, port/transformer mapping and charger limits | Reads static setup and clock from `env`. | Available configuration and clock. |
| Current occupancy and battery energy | `reconstruct_state` reads `charging_stations[].evs_connected` and each connected EV's `current_capacity`. | Observed plug state and SoC or current energy. |
| Connected EV capacity, power limits, requested target and departure | The base class derives these from `EVs_profiles`. It also takes efficiency and minimum SoC from the first profile. | Use limits and target for connected EVs only. Treat a departure as known only if communicated at plug-in. |
| Future EVs | `EVs_profiles` reveals the count, charger, arrival and departure steps, arrival energy, requested energy, capacity and power limits for EVs that have yet to connect. The base caches occupancy and state/limit arrays (`u`, `x_init`, `x_final`, `x_max_batt`, and power bounds), then uses them across the horizon. | **Hidden future input.** Plan for connected EVs only. Read new arrivals when they connect. |
| Buy and sell prices | The base copies the simulator's complete `charge_prices[0, :]` and `discharge_prices[0, :]`; the objectives use the horizon slice. | Current tariff is available. **Future realized prices are hidden** unless exposed through a declared published tariff. Start with current-price persistence. |
| Transformer load and PV | eMPC/OCMF use forecast arrays beyond the first slot. The first slot reads realized arrays at `tr.current_step + 1`, which aligns with the current decision after a normal step but selects index 1 at reset when `tr.current_step == 0`. | Use explicitly time-aligned current load and PV, then persistence or an approved forecast. **Future realized load and PV are hidden.** |
| Transformer limit and demand response | eMPC/OCMF call `get_power_limits(t, H)`, which exposes reductions after the configured notice. The oracle reads full realized `max_power`. | Current cap and notified limits are available. **Unannounced future reductions are hidden.** |
| Full-episode EV2Gym oracle | `V2GProfitMaxOracle` and `V2GProfitMaxLoadsOracle` build a horizon of `simulation_length`, use `update_tr_power_oracle` to load realized transformer limit, load and PV arrays, and cache the action sequence. | **Privileged-information oracle.** Exclude it from teacher labels. |

Source traces: [upstream eMPC](https://github.com/CesarDiazLondono/MPC-G2V-V2G/blob/58f9d79e7185aed6598894c184075012249aa838/eMPC.py), [upstream OCMF and base](https://github.com/CesarDiazLondono/MPC-G2V-V2G/tree/58f9d79e7185aed6598894c184075012249aa838), [EV2Gym oracle and base used locally](https://github.com/StavrosOrf/EV2Gym/tree/55ef368c25a58476a9eeaed5111f112a63a38ca8/ev2gym/baselines/mpc).

## Teacher to implement in A-T1

Use `scipy.optimize.linprog(method="highs")`. Replan for 10 steps (2.5 hours) and send only the first action. Give the solver and the learned policy the same explicit decision-time inputs. The A-M1 smoke-test state slices future simulator prices and subtracts already negative PV. Use a current or published tariff and compute net non-EV load as inflexible load plus signed PV. [SciPy 1.13.1 HiGHS documentation](https://docs.scipy.org/doc/scipy-1.13.1/reference/optimize.linprog-highs.html)

1. Use one signed power variable per connected EV and interval. Zero power after its declared departure and for empty ports. Convert the first power to EV2Gym's normalized action using the charger rating for that direction.
2. Use linear battery energy updates `E_next = E + P × 0.25 h` with unit efficiency, fixed EV/charger power bounds and battery energy bounds. Bound aggregate grid power using predicted net non-EV load and the transformer limits.
3. Minimize EV import cost minus export revenue plus a large departure-shortfall penalty. For buy price ≥ sell price, the signed tariff is convex and needs no mode binaries. Use a soft departure target, or a soft horizon-end target that leaves enough time to finish charging at the EV's maximum rate.

Start with persistence for load, PV and prices, using already-notified transformer reductions where available. The model approximates EV2Gym's efficiency and charging taper and omits battery aging and distribution power flow. Record failed solves and skip those labels. This audit selects the model; full rollouts and measured simulator violations belong to A-T1.
