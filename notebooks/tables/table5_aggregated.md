## Tabella 5 — Aggregazione same/cross-dataset

| loss | split | auc_mean | auc_std | eer_mean | eer_std |
|---|---|---|---|---|---|
| bce | iam_to_iam | 0.854 | 0.070 | 21.4 | 8.3 |
| contrastive | iam_to_iam | 0.977 | 0.006 | 7.6 | 1.3 |
| triplet | iam_to_iam | 0.939 | 0.010 | 13.6 | 1.4 |
| bce | iam_to_rimes | 0.643 | 0.137 | 39.5 | 10.1 |
| contrastive | iam_to_rimes | 0.788 | 0.012 | 28.7 | 1.2 |
| triplet | iam_to_rimes | 0.784 | 0.047 | 29.0 | 4.1 |
| bce | rimes_to_iam | 0.699 | 0.083 | 33.8 | 8.4 |
| contrastive | rimes_to_iam | 0.911 | 0.038 | 16.2 | 4.6 |
| triplet | rimes_to_iam | 0.888 | 0.042 | 18.7 | 4.5 |
| bce | rimes_to_rimes | 0.865 | 0.132 | 19.6 | 11.6 |
| contrastive | rimes_to_rimes | 0.985 | 0.002 | 5.6 | 0.4 |
| triplet | rimes_to_rimes | 0.981 | 0.003 | 6.4 | 0.5 |
