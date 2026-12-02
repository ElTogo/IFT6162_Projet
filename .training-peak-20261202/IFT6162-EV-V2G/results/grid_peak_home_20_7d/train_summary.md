# B-T1 MPC imitation training

Trained the 399 → 256 → 256 → 20 Tanh MLP on the MPC teacher’s first normalized action.
The observation contract uses one transformer and a 96-step horizon.

- Training used 1,344 rows from 2 seeds (110, 111).
- Validation used 672 rows from unseen seeds 118.
- Adam used a learning rate of 0.001 and batch size 256. Normalization was fit on the training split only.
- Ran 31 epochs. The best validation MSE was **0.012980** at epoch **19**.
- Mean validation MAE across chargers was **0.0612** in normalized action units.

| Charger index | Validation MAE |
|---:|---:|
| 0 | 0.0601 |
| 1 | 0.0656 |
| 2 | 0.0676 |
| 3 | 0.0639 |
| 4 | 0.0550 |
| 5 | 0.0491 |
| 6 | 0.0614 |
| 7 | 0.0687 |
| 8 | 0.0508 |
| 9 | 0.0710 |
| 10 | 0.0613 |
| 11 | 0.0759 |
| 12 | 0.0644 |
| 13 | 0.0567 |
| 14 | 0.0462 |
| 15 | 0.0554 |
| 16 | 0.0621 |
| 17 | 0.0658 |
| 18 | 0.0606 |
| 19 | 0.0620 |

Validation measures action imitation on unseen EV seeds.

See the [epoch log](training_log.csv), [training curve](training_curve.png), and [configuration and hashes](../models/training_config.json).
