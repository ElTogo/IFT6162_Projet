# Parking-lot MPC demonstrations

The bundled NumPy archives contain load-leveling demonstrations for 10 charging stations. Each episode uses 112 intervals of 15 minutes and the same [demand trace](hydro_quebec_demand.csv). The transformer target is 55 kW for even seeds and 70 kW for odd seeds.

| Split | Seeds | Episodes | Samples |
| --- | --- | ---: | ---: |
| [Training](train/mpc.npz) | 100–116 | 17 | 1,904 |
| [Validation](val/mpc.npz) | 117–119 | 3 | 336 |
| [Test](test/mpc.npz) | 120–123 | 4 | 448 |

Each sample pairs 202 observation features (`obs`) with 10 normalized charger commands (`action_mpc`). Positive values charge, negative values discharge and zero requests no power. The remaining fields identify the episode, seed, interval and scenario and record solver runtime in seconds.

The [residential experiment](../../README.md#reproduce-the-full-comparison) generates separate 20-station datasets for each battery reserve.
