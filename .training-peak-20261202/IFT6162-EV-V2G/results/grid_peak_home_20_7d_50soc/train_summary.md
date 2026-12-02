# B-T1 MPC imitation training

Trained the 399 → 256 → 256 → 20 Tanh MLP on the MPC teacher’s first normalized action.
The observation contract uses one transformer and a 96-step horizon.

- Training used 1,344 rows from 2 seeds (110, 111).
- Validation used 672 rows from unseen seeds 118.
- Adam used a learning rate of 0.001 and batch size 256. Normalization was fit on the training split only.
- Ran 42 epochs. The best validation MSE was **0.013253** at epoch **30**.
- Mean validation MAE across chargers was **0.0639** in normalized action units.

| Charger index | Validation MAE |
|---:|---:|
| 0 | 0.0565 |
| 1 | 0.0704 |
| 2 | 0.0702 |
| 3 | 0.0664 |
| 4 | 0.0604 |
| 5 | 0.0441 |
| 6 | 0.0679 |
| 7 | 0.0643 |
| 8 | 0.0586 |
| 9 | 0.0709 |
| 10 | 0.0676 |
| 11 | 0.0746 |
| 12 | 0.0718 |
| 13 | 0.0610 |
| 14 | 0.0591 |
| 15 | 0.0693 |
| 16 | 0.0598 |
| 17 | 0.0633 |
| 18 | 0.0561 |
| 19 | 0.0661 |

Validation measures action imitation on unseen EV seeds.

See the [epoch log](training_log.csv), [training curve](training_curve.png), and [configuration and hashes](../models/training_config.json).
