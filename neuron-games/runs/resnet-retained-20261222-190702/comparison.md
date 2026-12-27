# FP32 ResNet-18 · previous-step retention

18/36 runs · 2250/4500 epochs · Estimated finish Dec 23 02:59 local

All arms use full 128-image forward batches. Retained NG saves 64 or 96 rows. Each dataset uses six paired seeds (4–9). Only complete triplets contribute to comparisons.

## CIFAR-10

| Seed | Arm | Test % | Training kJ | MMAC/image | Peak MiB |
|---|---|---:|---:|---:|---:|
| 4 | bp | 92.68 | 77.40 | 1664.50 | 879.84 |
| 4 | ng | 92.30 | 61.51 | 1301.77 | 952.69 |
| 4 | retained | 92.60 | 63.45 | 1281.44 | 810.46 |
| 5 | bp | 92.38 | 76.65 | 1664.50 | 877.96 |
| 5 | ng | 92.43 | 59.13 | 1267.08 | 961.29 |
| 5 | retained | 92.26 | 62.04 | 1256.56 | 816.12 |
| 6 | bp | 92.36 | 76.44 | 1664.50 | 877.96 |
| 6 | ng | 92.20 | 58.54 | 1252.01 | 961.29 |
| 6 | retained | 92.11 | 58.87 | 1198.40 | 816.12 |
| Mean | bp | 92.47 | 76.83 | 1664.50 | 878.59 |
| Mean | ng | 92.31 | 59.72 | 1273.62 | 958.42 |
| Mean | retained | 92.32 | 61.45 | 1245.47 | 814.23 |
| Gain | retained vs bp | -0.15 pp | +20.01% | +25.17% | +7.33% |
| Gain | retained vs ng | +0.01 pp | -2.90% | +2.21% | +15.04% |

## CIFAR-100

| Seed | Arm | Test % | Training kJ | MMAC/image | Peak MiB |
|---|---|---:|---:|---:|---:|
| 4 | bp | 75.42 | 308.00 | 1664.64 | 878.54 |
| 4 | ng | 74.14 | 247.56 | 1312.69 | 962.12 |
| 4 | retained | 74.87 | 241.33 | 1217.95 | 816.94 |
| 5 | bp | 75.44 | 305.77 | 1664.64 | 878.54 |
| 5 | ng | 74.74 | 250.26 | 1336.69 | 962.12 |
| 5 | retained | 75.12 | 241.89 | 1228.12 | 816.94 |
| 6 | bp | 75.57 | 308.35 | 1664.64 | 878.54 |
| 6 | ng | 75.02 | 227.64 | 1221.75 | 962.12 |
| 6 | retained | 75.83 | 241.39 | 1226.52 | 816.94 |
| Mean | bp | 75.48 | 307.37 | 1664.64 | 878.54 |
| Mean | ng | 74.63 | 241.82 | 1290.38 | 962.12 |
| Mean | retained | 75.27 | 241.53 | 1224.19 | 816.94 |
| Gain | retained vs bp | -0.20 pp | +21.42% | +26.46% | +7.01% |
| Gain | retained vs ng | +0.64 pp | +0.12% | +5.13% | +15.09% |

Positive gains favor retained NG. Savings use ratios of means. Final two-sided paired sign tests exclude ties and are unadjusted across outcomes. A nonsignificant accuracy difference does not establish equivalence.
