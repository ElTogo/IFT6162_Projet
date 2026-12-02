# B-T1 MPC imitation training

Trained the 399 → 128 → 128 → 20 Tanh MLP on the MPC teacher’s first normalized action.
The observation contract uses one transformer and a 96-step horizon.

- Training used 1,904 rows from 17 seeds (100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116).
- Validation used 336 rows from unseen seeds 117, 118, 119.
- Adam used a learning rate of 0.001 and batch size 256. Normalization was fit on the training split only.
- Ran 24 epochs. The best validation MSE was **0.004215** at epoch **12**.
- Mean validation MAE across chargers was **0.0245** in normalized action units.

| Charger index | Validation MAE |
|---:|---:|
| 0 | 0.0240 |
| 1 | 0.0249 |
| 2 | 0.0267 |
| 3 | 0.0272 |
| 4 | 0.0185 |
| 5 | 0.0200 |
| 6 | 0.0169 |
| 7 | 0.0277 |
| 8 | 0.0197 |
| 9 | 0.0271 |
| 10 | 0.0251 |
| 11 | 0.0286 |
| 12 | 0.0215 |
| 13 | 0.0238 |
| 14 | 0.0293 |
| 15 | 0.0313 |
| 16 | 0.0254 |
| 17 | 0.0189 |
| 18 | 0.0261 |
| 19 | 0.0275 |

Validation measures action imitation on unseen EV seeds.

See the [epoch log](training_log.csv), [training curve](training_curve.png), and [configuration and hashes](../models/training_config.json).
