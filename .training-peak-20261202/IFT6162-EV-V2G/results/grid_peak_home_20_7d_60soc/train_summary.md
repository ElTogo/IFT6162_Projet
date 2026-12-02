# B-T1 MPC imitation training

Trained the 399 → 256 → 256 → 20 Tanh MLP on the MPC teacher’s first normalized action.
The observation contract uses one transformer and a 96-step horizon.

- Training used 1,344 rows from 2 seeds (110, 111).
- Validation used 672 rows from unseen seeds 118.
- Adam used a learning rate of 0.001 and batch size 256. Normalization was fit on the training split only.
- Ran 21 epochs. The best validation MSE was **0.012497** at epoch **9**.
- Mean validation MAE across chargers was **0.0591** in normalized action units.

| Charger index | Validation MAE |
|---:|---:|
| 0 | 0.0516 |
| 1 | 0.0642 |
| 2 | 0.0657 |
| 3 | 0.0624 |
| 4 | 0.0587 |
| 5 | 0.0491 |
| 6 | 0.0511 |
| 7 | 0.0664 |
| 8 | 0.0565 |
| 9 | 0.0681 |
| 10 | 0.0617 |
| 11 | 0.0671 |
| 12 | 0.0612 |
| 13 | 0.0599 |
| 14 | 0.0514 |
| 15 | 0.0581 |
| 16 | 0.0495 |
| 17 | 0.0616 |
| 18 | 0.0569 |
| 19 | 0.0606 |

Validation measures action imitation on unseen EV seeds.

See the [epoch log](training_log.csv), [training curve](training_curve.png), and [configuration and hashes](../models/training_config.json).
