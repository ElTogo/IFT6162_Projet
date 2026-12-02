# B-T1 MPC imitation training

Trained the 299 → 128 → 128 → 10 Tanh MLP on the MPC teacher’s first normalized action.
The observation contract uses one transformer and a 96-step horizon.

- Training used 1,904 rows from 17 seeds (100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116).
- Validation used 336 rows from unseen seeds 117, 118, 119.
- Adam used a learning rate of 0.001 and batch size 256. Normalization was fit on the training split only.
- Ran 15 epochs. The best validation MSE was **0.005939** at epoch **3**.
- Mean validation MAE across chargers was **0.0327** in normalized action units.

| Charger index | Validation MAE |
|---:|---:|
| 0 | 0.0317 |
| 1 | 0.0331 |
| 2 | 0.0349 |
| 3 | 0.0355 |
| 4 | 0.0299 |
| 5 | 0.0262 |
| 6 | 0.0329 |
| 7 | 0.0360 |
| 8 | 0.0347 |
| 9 | 0.0318 |

Validation measures action imitation on unseen EV seeds.

See the [epoch log](training_log.csv), [training curve](training_curve.png), and [configuration and hashes](../models/training_config.json).
