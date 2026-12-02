# B-T1 MPC imitation training

Trained the 399 → 256 → 256 → 20 Tanh MLP on the MPC teacher’s first normalized action.
The observation contract uses one transformer and a 96-step horizon.

- Training used 1,344 rows from 2 seeds (110, 111).
- Validation used 672 rows from unseen seeds 118.
- Adam used a learning rate of 0.001 and batch size 256. Normalization was fit on the training split only.
- Ran 48 epochs. The best validation MSE was **0.012430** at epoch **36**.
- Mean validation MAE across chargers was **0.0583** in normalized action units.

| Charger index | Validation MAE |
|---:|---:|
| 0 | 0.0477 |
| 1 | 0.0620 |
| 2 | 0.0676 |
| 3 | 0.0609 |
| 4 | 0.0521 |
| 5 | 0.0437 |
| 6 | 0.0546 |
| 7 | 0.0572 |
| 8 | 0.0576 |
| 9 | 0.0592 |
| 10 | 0.0626 |
| 11 | 0.0668 |
| 12 | 0.0705 |
| 13 | 0.0585 |
| 14 | 0.0560 |
| 15 | 0.0615 |
| 16 | 0.0573 |
| 17 | 0.0587 |
| 18 | 0.0573 |
| 19 | 0.0551 |

Validation measures action imitation on unseen EV seeds.

See the [epoch log](training_log.csv), [training curve](training_curve.png), and [configuration and hashes](../models/training_config.json).
