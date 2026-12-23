## Tabella 2 — AUC per backbone x loss

#### Split: `iam_to_iam`

| backbone | bce | contrastive | triplet |
|---|---|---|---|
| efficientnet_b0 | 0.784 | 0.983 | 0.947 |
| efficientnet_b1 | 0.933 | 0.982 | 0.943 |
| mobilenet_v3_large | 0.810 | 0.980 | 0.921 |
| mobilenet_v3_small | 0.939 | 0.970 | 0.942 |
| resnet18 | 0.869 | 0.979 | 0.947 |
| resnet34 | 0.790 | 0.970 | 0.933 |

#### Split: `iam_to_rimes`

| backbone | bce | contrastive | triplet |
|---|---|---|---|
| efficientnet_b0 | 0.803 | 0.776 | 0.847 |
| efficientnet_b1 | 0.544 ⚠️ | 0.777 | 0.800 |
| mobilenet_v3_large | 0.512 ⚠️ | 0.792 | 0.715 |
| mobilenet_v3_small | 0.505 ⚠️ | 0.785 | 0.786 |
| resnet18 | 0.736 | 0.791 | 0.747 |
| resnet34 | 0.758 | 0.809 | 0.808 |

#### Split: `rimes_to_iam`

| backbone | bce | contrastive | triplet |
|---|---|---|---|
| efficientnet_b0 | 0.736 | 0.905 | 0.929 |
| efficientnet_b1 | 0.640 | 0.925 | 0.867 |
| mobilenet_v3_large | 0.666 | 0.849 | 0.908 |
| mobilenet_v3_small | 0.585 | 0.893 | 0.838 |
| resnet18 | 0.761 | 0.949 | 0.935 |
| resnet34 | 0.807 | 0.949 | 0.850 |

#### Split: `rimes_to_rimes`

| backbone | bce | contrastive | triplet |
|---|---|---|---|
| efficientnet_b0 | 0.856 | 0.984 | 0.984 |
| efficientnet_b1 | 0.603 | 0.987 | 0.983 |
| mobilenet_v3_large | 0.936 | 0.983 | 0.979 |
| mobilenet_v3_small | 0.936 | 0.986 | 0.978 |
| resnet18 | 0.939 | 0.989 | 0.984 |
| resnet34 | 0.918 | 0.985 | 0.981 |
