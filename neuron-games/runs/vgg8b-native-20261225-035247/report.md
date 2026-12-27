# VGG8B on CIFAR-10

Seed 4. Same native batch, order, augmentation seed and optimizer within each group.
Target is 91.5% trailing three-epoch validation accuracy. Test is final epoch only.
Costs exclude evaluation. PMAC includes direct affine work and marginal RMS probes.
Memory is peak allocated training MiB including the resident training set.
Participation is the backward MAC-weighted share of full learning rows.

| Batch | Rule | Test % | Best rolling % | Hit epoch | Hit kJ | Hit PMAC | Total kJ | Total PMAC | Peak MiB | Participation % |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 80 | bp | 92.99 | 93.47 | 39 | 81.42 | 4.992 | 104.31 | 6.400 | 816.0 | 100.0 |
| 80 | marginal | 93.28 | 93.01 | 38 | 82.41 | 4.854 | 108.44 | 6.390 | 813.0 | 99.8 |
| 80 | current | 91.92 | 91.88 | 47 | 66.21 | 3.835 | 69.96 | 4.052 | 685.7 | 44.9 |
| 128 | bp | 92.54 | 92.63 | 36 | 76.11 | 4.608 | 105.67 | 6.400 | 1135.7 | 100.0 |
| 128 | marginal | 92.58 | 92.64 | 39 | 85.50 | 4.959 | 109.75 | 6.367 | 1107.1 | 99.2 |
| 128 | current | 91.36 | 91.40 | miss | — | — | 69.55 | 3.994 | 893.0 | 43.6 |
| 64 | bp | 93.08 | 93.25 | 40 | 82.29 | 5.120 | 102.71 | 6.400 | 707.6 | 100.0 |
| 64 | marginal | 93.14 | 92.76 | 41 | 87.19 | 5.245 | 106.26 | 6.397 | 711.7 | 99.9 |
| 64 | current | 92.14 | 91.89 | 47 | 66.58 | 3.793 | 70.22 | 3.998 | 611.4 | 43.7 |
| 256 | bp | 92.17 | 92.22 | 38 | 78.07 | 4.864 | 102.73 | 6.400 | 1994.5 | 100.0 |
| 256 | marginal | 91.69 | 92.29 | 39 | 81.72 | 4.865 | 105.40 | 6.273 | 1895.9 | 97.0 |
| 256 | current | 90.96 | 90.81 | miss | — | — | 67.65 | 4.083 | 1465.0 | 45.6 |
| 32 | bp | 93.13 | 93.53 | 45 | 98.86 | 5.760 | 109.78 | 6.400 | 494.6 | 100.0 |
| 32 | marginal | 93.41 | 93.37 | 46 | 103.80 | 5.888 | 112.81 | 6.400 | 514.4 | 100.0 |
| 32 | current | 91.94 | 91.73 | 50 | 83.96 | 3.979 | 83.96 | 3.979 | 478.3 | 43.2 |
