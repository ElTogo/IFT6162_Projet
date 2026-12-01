# B-M1 feature and action schema for constant grid demand

`encode_observation(env, target_kw)` returns a flat NumPy `float64` array
of **202 values** for ten chargers and one transformer with the current
96-step horizon. Each additional charger adds ten values to the base
observation. The field indices below assume ten chargers.
It directly feeds
`LoadLevelingMPC.action_from_observation(observation)` and is the input
contract for the single-transformer MLP and MPC demonstration dataset. Scaling is identity
for every field. If training later standardizes inputs, fit those statistics
on training episodes and apply them at the model boundary.

## Charger slots

The first 100 values are ten consecutive blocks of ten values, in
EV2Gym's `env.charging_stations` order. One slot represents one charger
with one port. A disconnected slot is ten zeros. There is no reshuffling
when an EV leaves or arrives.

| Offset within slot | Feature | Units | Source |
|---:|---|---|---|
| 0 | Occupancy mask | 0 or 1 | Whether the port has a connected EV |
| 1 | Current battery energy | kWh | Connected EV's `current_capacity` |
| 2 | Battery capacity | kWh | Connected EV's `battery_capacity` |
| 3 | Minimum battery energy | kWh | Connected EV's `min_battery_capacity` |
| 4 | Requested departure energy | kWh | Connected EV's `desired_capacity` |
| 5 | Usable steps before departure | steps | Communicated departure step minus current step plus one |
| 6 | Maximum requested charge power | kW | Smaller of charger rating and EV AC limit |
| 7 | Maximum requested discharge magnitude | kW | Smaller of charger rating and EV discharge limit. Zero with V2G disabled. |
| 8 | Charger charge rating | kW | Station's `get_max_power()` |
| 9 | Charger discharge rating magnitude | kW | Negated station `get_min_power()` |

## Grid and context

| Vector index | Feature | Units | Source |
|---:|---|---|---|
| 100 | Current step | steps | `env.current_step`, zero-based |
| 101 | Steps left in episode | steps | Simulation length minus current step, including current step |
| 102 | Step duration | h | Configured EV2Gym minutes divided by 60 |
| 103 | Current net background power for transformer 0 | kW | Current scaled Hydro-Québec replay load plus signed PV |
| 104 | Current lower power bound for transformer 0 | kW | Current `transformer.min_power`, held constant across the horizon |
| 105 | Requested net EV power to hit the site target | kW | Site target minus the sum of current net background powers |
| 106–201 | Upper power bounds for transformer 0 | kW | Current measured cap, then EV2Gym's announced-limit API. Zero padding after episode end. |

With multiple transformers, the encoder appends one zero-based transformer
index per charger in charger order, followed by one block per additional
transformer in simulator order. Each block contains current net background power, current
export floor, and 96 import ceilings. Cost mode appends the buy and sell
tariffs after the complete observation.

## Information and action contract

The provincial Hydro-Québec trace supplies the shape of the simulated local
load. The fixed target is for the whole parking lot. A positive
value at index 105 calls for net EV charging and a negative value calls
for net discharge. This value is a tracking goal. The MPC constrains its
requests using charger limits, available battery energy, and transformer
limits, and penalizes departure shortfall.

- The experiment assumes each EV communicates its departure time and target
  when it connects. If those fields are unavailable in a different setup,
  revise the schema or define an explicit estimator before generating labels.
  Missing required fields stop encoding. Non-finite values are rejected.
- The MPC holds the current background power constant across its horizon.
  Future arrivals, realized prices, and realized future load or PV are
  excluded. Prices are absent because the current load-leveling objective
  uses target deviation and departure shortfall.
- The output is one action per charger in the same slot order. The bounds are
  `[-1, 1]`. Positive requests charge, negative requests discharge, and
  zero requests idle. The MPC returns zero for unoccupied slots and
  normalizes kW by the charger rating for the selected direction.

## Handoff example for Teammate A

These historical values use the earlier ten-step horizon. They come from
seed 42 of the Hydro-Québec replay at a 70 kW
target. The upstream observation had 82 values at reset and at step 32.
The shared encoder produced 116 finite values at both. Numbers below are
rounded for display. Use the full-precision encoder output for labels.

At reset all ten slots are zero. The context is
`[0, 112, 0.25, 56.665760, -100, 13.334240]`, followed by ten import caps of
100 kW. The teacher returns ten zero actions.

At step 32 the context is `[32, 80, 0.25, 40.712940, -100, 29.287060]`.
The announced import caps show a reduction beginning in three steps.

```text
slot 0   [1, 35.41, 57.5, 5, 57.5, 13, 11, 11, 22.17025, 22.17025]
slot 1   [1, 51.31, 57.5, 5, 57.5, 20, 11, 11, 22.17025, 22.17025]
slot 4   [1, 47.36, 57.5, 5, 57.5, 10, 11, 11, 22.17025, 22.17025]
slot 7   [1, 55.57, 57.5, 5, 57.5, 18, 11, 11, 22.17025, 22.17025]
slot 8   [1, 74.23, 77.0, 5, 77.0, 17, 11, 11, 22.17025, 22.17025]
slot 9   [1, 39.71, 46.3, 5, 46.3, 26, 7.4, 7.4, 22.17025, 22.17025]
caps     [100, 100, 100, 74.755176, 74.755176, 74.755176, 74.755176, 100, 100, 100]
action   [0.016238, 0, 0, 0, 0, 0, 0, 0, 0, 0.333781]
```

Slots 2, 3, 5 and 6 are each ten zeros. For A-T2, first call
`observation = encode_observation(env, target_kw)`, then
`action = teacher.action_from_observation(observation)`. Save both
before calling `env.step(action.copy())`, since EV2Gym can change the
action array in place.
