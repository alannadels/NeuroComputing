# Neuron Games · VGG8B on CIFAR-10

24 of 24 results verified. Each result covers 50 epochs. The table updates after each job.

## Mean of completed seeds

| Method | n | Test % | GPU kJ | PMAC | Peak MiB | Seconds | W | Conv % |
|---|---|---|---|---|---|---|---|---|
| BP 32 | 3 | 93.66 | 111.01 | 6.4002 | 493.27 | 411.53 | 269.76 | 100.00 |
| BP 16 | 3 | 93.39 | 134.56 | 6.4002 | 389.79 | 538.03 | 250.12 | 100.00 |
| Dense KP | 3 | 93.57 | 108.52 | 6.4002 | 487.90 | 400.03 | 271.30 | 100.00 |
| Fixed symmetric | 3 | 92.25 | 77.77 | 3.8740 | 353.24 | 295.11 | 263.54 | 40.62 |
| Fixed KP | 3 | 92.09 | 81.02 | 3.8740 | 389.53 | 312.89 | 258.94 | 40.62 |
| Random KP | 3 | 91.70 | 81.57 | 3.8704 | 488.48 | 317.74 | 256.70 | 40.54 |
| H3 symmetric | 3 | 91.67 | 82.32 | 4.0526 | 453.30 | 323.56 | 254.36 | 44.82 |
| H3 KP | 3 | 92.88 | 82.32 | 3.8704 | 489.18 | 331.11 | 248.60 | 40.54 |

## Paired differences

H3 KP minus each control on shared seeds. Positive test points and negative resource differences favor H3. Parentheses give sample standard deviations when multiple paired seeds are available.

| Control | Paired seeds | Test points | GPU kJ | PMAC | Peak MiB | Seconds |
|---|---|---|---|---|---|---|
| BP 32 | 7, 8, 9 | -0.783 (0.684) | -28.698 (0.961) | -2.530 (0.088) | -4.094 (1.070) | -80.420 (3.171) |
| BP 16 | 7, 8, 9 | -0.510 (0.577) | -52.246 (1.419) | -2.530 (0.088) | +99.381 (1.422) | -206.921 (10.189) |
| Dense KP | 7, 8, 9 | -0.687 (0.576) | -26.209 (1.511) | -2.530 (0.088) | +1.275 (1.422) | -68.919 (7.357) |
| Fixed symmetric | 7, 8, 9 | +0.630 (0.582) | +4.542 (1.275) | -0.004 (0.088) | +135.936 (1.422) | +35.997 (4.852) |
| Fixed KP | 7, 8, 9 | +0.790 (0.617) | +1.295 (1.279) | -0.004 (0.088) | +99.646 (1.422) | +18.218 (3.782) |
| Random KP | 7, 8, 9 | +1.183 (0.735) | +0.747 (0.424) | +0.000 (0.000) | +0.699 (0.007) | +13.368 (2.238) |
| H3 symmetric | 7, 8, 9 | +1.210 (0.763) | -0.002 (3.754) | -0.182 (0.190) | +35.872 (1.422) | +7.548 (12.311) |

## Individual results

| Method | n | Test % | GPU kJ | PMAC | Peak MiB | Seconds | W | Conv % |
|---|---|---|---|---|---|---|---|---|
| Seed 7 · BP 32 | 1 | 93.31 | 111.01 | 6.4002 | 492.84 | 412.06 | 269.41 | 100.00 |
| Seed 7 · BP 16 | 1 | 93.35 | 135.07 | 6.4002 | 389.79 | 544.10 | 248.24 | 100.00 |
| Seed 7 · Dense KP | 1 | 93.55 | 109.22 | 6.4002 | 487.90 | 405.23 | 269.53 | 100.00 |
| Seed 7 · Fixed symmetric | 1 | 92.35 | 78.20 | 3.8740 | 353.24 | 297.26 | 263.05 | 40.62 |
| Seed 7 · Fixed KP | 1 | 91.94 | 81.30 | 3.8740 | 389.53 | 314.01 | 258.91 | 40.62 |
| Seed 7 · Random KP | 1 | 91.86 | 80.54 | 3.7981 | 486.89 | 315.39 | 255.37 | 38.84 |
| Seed 7 · H3 symmetric | 1 | 91.01 | 84.84 | 4.1677 | 453.30 | 332.16 | 255.41 | 47.53 |
| Seed 7 · H3 KP | 1 | 93.04 | 81.27 | 3.7981 | 487.59 | 327.99 | 247.77 | 38.84 |
| Seed 8 · BP 32 | 1 | 93.84 | 111.13 | 6.4002 | 493.48 | 411.19 | 270.27 | 100.00 |
| Seed 8 · BP 16 | 1 | 93.44 | 135.20 | 6.4002 | 389.79 | 541.53 | 249.66 | 100.00 |
| Seed 8 · Dense KP | 1 | 93.61 | 108.60 | 6.4002 | 487.90 | 399.10 | 272.10 | 100.00 |
| Seed 8 · Fixed symmetric | 1 | 92.26 | 77.96 | 3.8740 | 353.24 | 295.86 | 263.51 | 40.62 |
| Seed 8 · Fixed KP | 1 | 92.20 | 80.76 | 3.8740 | 389.53 | 311.58 | 259.19 | 40.62 |
| Seed 8 · Random KP | 1 | 91.83 | 82.94 | 3.9688 | 489.65 | 321.23 | 258.20 | 42.85 |
| Seed 8 · H3 symmetric | 1 | 91.20 | 83.63 | 4.1561 | 453.30 | 326.42 | 256.19 | 47.25 |
| Seed 8 · H3 KP | 1 | 92.28 | 83.28 | 3.9688 | 490.34 | 332.84 | 250.20 | 42.85 |
| Seed 9 · BP 32 | 1 | 93.84 | 110.90 | 6.4002 | 493.48 | 411.35 | 269.60 | 100.00 |
| Seed 9 · BP 16 | 1 | 93.38 | 133.42 | 6.4002 | 389.79 | 528.46 | 252.46 | 100.00 |
| Seed 9 · Dense KP | 1 | 93.54 | 107.75 | 6.4002 | 487.90 | 395.76 | 272.27 | 100.00 |
| Seed 9 · Fixed symmetric | 1 | 92.14 | 77.16 | 3.8740 | 353.24 | 292.22 | 264.05 | 40.62 |
| Seed 9 · Fixed KP | 1 | 92.13 | 81.00 | 3.8740 | 389.53 | 313.09 | 258.72 | 40.62 |
| Seed 9 · Random KP | 1 | 91.40 | 81.22 | 3.8442 | 488.89 | 316.61 | 256.53 | 39.93 |
| Seed 9 · H3 symmetric | 1 | 92.80 | 78.49 | 3.8341 | 453.30 | 312.12 | 251.47 | 39.69 |
| Seed 9 · H3 KP | 1 | 93.32 | 82.40 | 3.8443 | 489.59 | 332.50 | 247.83 | 39.93 |

## Energy to validation targets

First epoch and cumulative training kJ when the three-epoch validation mean reached the threshold.

| Seed | Method | 90% | 91% | 92% | 93% |
|---|---|---|---|---|---|
| 7 | BP 32 | 40 / 88.85 | 42 / 93.29 | 46 / 102.15 | 50 / 111.01 |
| 7 | BP 16 | 49 / 132.37 | 50 / 135.07 | 50 / 135.07 | Missed |
| 7 | Dense KP | 39 / 85.27 | 42 / 91.81 | 46 / 100.52 | 48 / 104.87 |
| 7 | Fixed symmetric | 46 / 71.95 | 48 / 75.08 | 50 / 78.20 | Missed |
| 7 | Fixed KP | 46 / 74.82 | 48 / 78.06 | 49 / 79.68 | Missed |
| 7 | Random KP | 48 / 77.55 | 50 / 80.54 | Missed | Missed |
| 7 | H3 symmetric | 48 / 81.83 | 50 / 84.84 | Missed | Missed |
| 7 | H3 KP | 41 / 67.99 | 44 / 72.43 | 46 / 75.35 | 48 / 78.27 |
| 8 | BP 32 | 40 / 89.18 | 42 / 93.57 | 45 / 100.16 | 47 / 104.55 |
| 8 | BP 16 | 47 / 127.12 | 49 / 132.51 | 50 / 135.20 | Missed |
| 8 | Dense KP | 37 / 80.34 | 42 / 91.17 | 44 / 95.54 | 47 / 102.07 |
| 8 | Fixed symmetric | 46 / 71.75 | 48 / 74.87 | 49 / 76.41 | Missed |
| 8 | Fixed KP | 46 / 74.28 | 48 / 77.52 | 49 / 79.14 | Missed |
| 8 | Random KP | 48 / 79.94 | 49 / 81.43 | Missed | Missed |
| 8 | H3 symmetric | 48 / 80.66 | 50 / 83.63 | Missed | Missed |
| 8 | H3 KP | 45 / 75.81 | 47 / 78.77 | 50 / 83.28 | Missed |
| 9 | BP 32 | 40 / 89.01 | 43 / 95.57 | 46 / 102.14 | 49 / 108.71 |
| 9 | BP 16 | 48 / 128.10 | 49 / 130.76 | 50 / 133.42 | Missed |
| 9 | Dense KP | 41 / 88.41 | 42 / 90.56 | 46 / 99.16 | 48 / 103.46 |
| 9 | Fixed symmetric | 46 / 71.01 | 49 / 75.62 | 50 / 77.16 | Missed |
| 9 | Fixed KP | 47 / 76.16 | 48 / 77.78 | 50 / 81.00 | Missed |
| 9 | Random KP | 48 / 78.25 | 49 / 79.72 | Missed | Missed |
| 9 | H3 symmetric | 42 / 67.21 | 44 / 70.05 | 47 / 74.25 | 49 / 77.04 |
| 9 | H3 KP | 41 / 68.98 | 45 / 74.96 | 48 / 79.39 | 49 / 80.88 |

## Interpretation

- Each seed shares the same initialization and per-epoch image order. BP 16 rebatches all images and takes 2,813 steps per epoch. Other arms take 1,407. Rebatching can change random crops, BatchNorm statistics and cumulative per-step decay.
- Both fixed controls take the first 13 rows of each shuffled batch of 32, or 3 of 8 on the last batch. This was chosen near the exploratory H3 average. It uses no controller schedule. The older fixed KP used different layer counts learned by NG-V1 and is kept separate.
- The symmetric control uses current forward weights to propagate messages. It shares the same sparse operators as KP. BatchNorm learns from selected rows with full forward statistics. The two dense BP controls use standard PyTorch autograd.
- H3 uses q=3. H3 symmetric calculates its own probabilities using its own signals. Random KP draws uniform subsets independently and replays H3 KP counts exactly with inverse inclusion weighting. Its energy excludes obtaining these counts. The classifier stays dense for every arm.
- All trials use the original learning rate, momentum and decay settings. This is a controlled comparison at one setting. H3 was selected using earlier seed-7 experiments. Only seeds 8 and 9 are new replications.
- Energy integrates GPU board power during training. Setup, test and validation are excluded. Peak memory is the maximum allocated by PyTorch. MAC estimates count affine work plus an allowance for scoring and scaling. Wall time includes data movement. Compare energy within measurement uncertainty.
- Reused results are seed-7 BP 32 and optimized H3 KP. Random replay requires its matching H3 checkpoint. All other trials start fresh.

## Source folders

- 7 · BP 32 — `neuron-games/runs/vgg8b-v1-ablations-20261225-132003/b32_s7_bp`
- 7 · BP 16 — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s7_bp16`
- 7 · Dense KP — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s7_dense_kp`
- 7 · Fixed symmetric — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s7_fixed_sym`
- 7 · Fixed KP — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s7_fixed_kp`
- 7 · Random KP — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s7_random_kp`
- 7 · H3 symmetric — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s7_h3_sym`
- 7 · H3 KP — `neuron-games/runs/vgg8b-h3-compact-20261226-1534/b32_s7_h3_compact_q3`
- 8 · BP 32 — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s8_bp32`
- 8 · BP 16 — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s8_bp16`
- 8 · Dense KP — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s8_dense_kp`
- 8 · Fixed symmetric — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s8_fixed_sym`
- 8 · Fixed KP — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s8_fixed_kp`
- 8 · Random KP — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s8_random_kp`
- 8 · H3 symmetric — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s8_h3_sym`
- 8 · H3 KP — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s8_h3_kp`
- 9 · BP 32 — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s9_bp32`
- 9 · BP 16 — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s9_bp16`
- 9 · Dense KP — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s9_dense_kp`
- 9 · Fixed symmetric — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s9_fixed_sym`
- 9 · Fixed KP — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s9_fixed_kp`
- 9 · Random KP — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s9_random_kp`
- 9 · H3 symmetric — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s9_h3_sym`
- 9 · H3 KP — `neuron-games/runs/vgg8b-h3-ablation-20261226-1610/s9_h3_kp`
