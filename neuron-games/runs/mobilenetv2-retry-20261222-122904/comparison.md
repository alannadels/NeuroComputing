# MobileNetV2 on CIFAR

Final test accuracy, training energy, estimated training MACs per image and peak allocated GPU memory. Each arrow goes from BP to NG. Savings use the ratio of paired means. Positive values favor NG.

## CIFAR-10 · 50 epochs

| Seed | Test % | kJ | Million MACs | Peak MiB |
|---|---:|---:|---:|---:|
| 1 | 92.46 → 76.11 | 91.41 → 64.60 | 263.04 → 198.38 | 2542.65 → 1914.74 |
| 2 | 91.58 → 73.83 | 90.64 → 61.99 | 263.04 → 191.09 | 2542.65 → 1914.74 |
| 3 | 91.95 → 79.74 | 90.60 → 68.62 | 263.04 → 214.12 | 2542.65 → 1914.74 |
| Mean | 92.00 → 76.56 | 90.89 → 65.07 | 263.04 → 201.19 | 2542.65 → 1914.74 |
| Sample SD | 0.44 → 2.98 | 0.46 → 3.34 | 0.00 → 11.77 | 0.00 → 0.00 |
| NG gain or savings | -15.44 pp | +28.40% | +23.51% | +24.70% |

## CIFAR-100 · 200 epochs

| Seed | Test % | kJ | Million MACs | Peak MiB |
|---|---:|---:|---:|---:|
| 1 | 76.11 → 67.32 | 364.21 → 268.69 | 263.39 → 208.92 | 2544.01 → 1916.65 |
| 2 | 75.93 → 62.43 | 363.18 → 256.24 | 263.39 → 198.66 | 2544.01 → 1916.65 |
| 3 | 75.84 → 70.21 | 364.40 → 263.40 | 263.39 → 204.87 | 2544.01 → 1916.65 |
| Mean | 75.96 → 66.65 | 363.93 → 262.77 | 263.39 → 204.15 | 2544.01 → 1916.65 |
| Sample SD | 0.14 → 3.93 | 0.65 → 6.25 | 0.00 → 5.17 | 0.00 → 0.00 |
| NG gain or savings | -9.31 pp | +27.80% | +22.49% | +24.66% |

12/12 runs complete. Only complete pairs contribute to means.

See resnet18/README.md for the protocol. Check errors.log if progress stops.
