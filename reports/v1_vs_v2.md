| Model | Data evaluasi | MAE (Rp miliar) | MdAPE (%) | RMSE (Rp miliar) | R2 | Run MLflow |
|---|---|---|---|---|---|---|
| v1 (champion) | validasi lama | 1.977 | 16.7 | 4.521 | 0.840 | `d100d4fd` |
| v1 (champion) | batch baru (holdout) | 4.618 | 24.2 | 9.759 | 0.725 | `d100d4fd` |
| v1 (champion) | test lama | 2.211 | 16.5 | 5.341 | 0.794 | `d100d4fd` |
| v2 (challenger) | validasi lama | 1.939 | 16.7 | 4.289 | 0.856 | `58fd4258` |
| v2 (challenger) | batch baru (holdout) | 4.172 | 21.9 | 9.015 | 0.765 | `58fd4258` |
| v2 (challenger) | test lama | 2.160 | 16.3 | 5.142 | 0.809 | `58fd4258` |

Keputusan: **DIPROMOSIKAN**. MAE data baru turun 9.7% (syarat >= 5%); MAE test lama membaik 2.3% (batas memburuk <= 3%).
