# ResNet-18 on CIFAR

Final test accuracy, training energy, estimated training MACs per image and peak allocated GPU memory. Each arrow goes from BP to NG. Savings use the ratio of paired means. Positive values favor NG.

## CIFAR-10 · 50 epochs

| Seed | Test % | kJ | Million MACs | Peak MiB |
|---|---:|---:|---:|---:|
| 1 | 92.18 → 92.64 | 77.06 → 62.29 | 1664.50 → 1323.96 | 878.23 → 960.94 |
| 2 | 92.39 → 91.89 | 76.63 → 61.46 | 1664.50 → 1318.55 | 878.23 → 960.94 |
| 3 | 92.30 → 92.59 | 76.23 → 67.57 | 1664.50 → 1448.94 | 878.23 → 960.94 |
| Mean | 92.29 → 92.37 | 76.64 → 63.77 | 1664.50 → 1363.82 | 878.23 → 960.94 |
| Sample SD | 0.11 → 0.42 | 0.42 → 3.31 | 0.00 → 73.77 | 0.00 → 0.00 |
| NG gain or savings | +0.08 pp | +16.79% | +18.06% | -9.42% |

## CIFAR-100 · 200 epochs

| Seed | Test % | kJ | Million MACs | Peak MiB |
|---|---:|---:|---:|---:|
| 1 | 75.49 → 74.86 | 306.63 → 239.54 | 1664.64 → 1283.86 | 878.80 → 961.78 |
| 2 | 75.24 → 74.99 | 305.17 → 241.02 | 1664.64 → 1291.54 | 878.80 → 961.78 |
| 3 | 75.33 → 75.04 | 304.85 → 245.40 | 1664.64 → 1316.49 | 878.80 → 961.78 |
| Mean | 75.35 → 74.96 | 305.55 → 241.99 | 1664.64 → 1297.30 | 878.80 → 961.78 |
| Sample SD | 0.13 → 0.09 | 0.95 → 3.04 | 0.00 → 17.06 | 0.00 → 0.00 |
| NG gain or savings | -0.39 pp | +20.80% | +22.07% | -9.44% |

12/12 runs complete. Only complete pairs contribute to means.

See resnet18/README.md for the protocol. Check errors.log if progress stops.
