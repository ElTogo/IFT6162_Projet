# Frozen learned-policy evaluation

The 20-action checkpoint replayed seeds 120–123 without parameter updates. Figures below are means and sample standard deviations across four episodes. The per-episode values are in [metrics_policy.csv](metrics_policy.csv).

| Quantity | Mean | Sample SD |
|---|---:|---:|
| Workday peak reduction (kW) | −2.65 | 3.93 |
| Net episode energy cost (CAD) | −7.16 | 14.61 |
| Departure target attainment (%) | 100.0 | 0.0 |
| Measured import overload (kWh) | 0.0 | 0.0 |
| Full action decision (ms) | 18.33 | 16.20 |
| Neural inference (ms) | 0.43 | 0.01 |
| Safety filter (ms) | 0.59 | 0.14 |

The policy lowered two peaks by less than 1 kW and raised two by 3.78 and 7.73 kW. Safety filtering and MPC recovery preserved all departures in these replays. Timing depends on the hardware and the number of recovery calls.
