# Frozen reference evaluation

The final configuration uses 20 one-port stations on one nominal 100 kW transformer. Each controller ran seeds 120–123 on the same date and independently reset EV2Gym. A fixed seed determines arrivals, battery specifications and initial charge. The [frozen configuration](frozen_test_config.json) records date assignments and file hashes.

| Controller | Mean workday peak reduction (kW) | Mean episode net energy cost (CAD) | Departures at target | Mean decision (ms) |
|---|---:|---:|---:|---:|
| AFAP | −19.81 | 24.77 | 80/80 | 0.52 |
| Online MPC | +6.90 | −8.88 | 80/80 | 40.47 |
| Learned policy | −2.65 | −7.16 | 80/80 | 18.33 |

Peak reduction is relative to archived Québec demand alone. The online MPC lowered the mean workday peak by 26.72 kW relative to AFAP on these four dates. Neither controller exceeded the measured transformer limits. Negative energy cost denotes net credit under EV2Gym’s simulated tariffs, which use a 2022 fallback for dates outside the bundled dataset. These are model-based accounting figures.

Perfect-demand replays are a separate hindsight diagnostic. They retain rolling MPC and revealed arrivals, so they are not a global full-information scheduling optimum.

Run the evaluation from the project folder with `python -s src/evaluate_final.py --archive data/hydro_quebec_archive.csv` after generating the 20-station data and checkpoint.
