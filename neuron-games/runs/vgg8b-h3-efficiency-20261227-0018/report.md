# H3 energy and fixed KP

VGG8B on CIFAR-10, batch 32, 50 epochs per completed run. Each pair uses the same initialization, shuffled image order and learning rates. The classifier and numerical forward pass stay dense. All arms use KP.

## Completed training runs

| Seed | Method | Test % | Last 3 val % | kJ | PMAC | Peak MiB | Seconds | W | Conv % |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | Fixed KP | 91.87 | 92.21 | 81.26 | 3.874 | 389.53 | 314.63 | 258.27 | 40.62 |
| 7 | Fixed KP + graph | 91.85 | 92.21 | 80.54 | 3.874 | 398.65 | 305.10 | 263.97 | 40.62 |
| 7 | Original H3 | 93.01 | 93.33 | 83.32 | 3.849 | 489.59 | 335.34 | 248.47 | 40.05 |
| 7 | H3 + graph | 92.88 | 93.37 | 82.88 | 3.882 | 498.40 | 324.79 | 255.19 | 40.81 |
| 7 | H3 + graph + pricing | 91.87 | 91.58 | 83.77 | 3.962 | 496.40 | 329.67 | 254.10 | 42.69 |

## Paired changes

Each row subtracts the control named in the third column. Positive test points and negative resource changes favor the first method.

| Seed | Method | Control | Test points | kJ | PMAC | MiB | Seconds |
|---:|---|---|---:|---:|---:|---:|---:|
| 7 | H3 + graph + pricing | Fixed KP + graph | +0.020 | +3.232 | +0.088 | +97.746 | +24.567 |
| 7 | H3 + graph + pricing | Fixed KP | +0.000 | +2.512 | +0.088 | +106.872 | +15.044 |
| 7 | H3 + graph + pricing | H3 + graph | -1.010 | +0.888 | +0.080 | -2.000 | +4.882 |
| 7 | H3 + graph | Original H3 | -0.130 | -0.441 | +0.033 | +8.808 | -10.554 |
| 7 | Fixed KP + graph | Fixed KP | -0.020 | -0.720 | +0.000 | +9.125 | -9.523 |
| 7 | H3 + graph | Fixed KP + graph | +1.030 | +2.344 | +0.008 | +99.746 | +19.685 |

## Training energy to validation accuracy

The entries give the first epoch and cumulative training kJ at which the trailing three-epoch validation mean reached each target. A dash marks an unreached target. The test set was scored only after 50 epochs.

| Seed | Method | 85% | 88% | 90% | 91% | 92% | 93% |
|---:|---|---:|---:|---:|---:|---:|---:|
| 7 | Fixed KP | 32 / 52.02 | 43 / 69.91 | 46 / 74.78 | 48 / 78.01 | 50 / 81.26 | — |
| 7 | Fixed KP + graph | 30 / 48.31 | 43 / 69.29 | 47 / 75.72 | 48 / 77.33 | 50 / 80.54 | — |
| 7 | Original H3 | 20 / 36.31 | 34 / 58.98 | 44 / 74.32 | 46 / 77.30 | 47 / 78.81 | 49 / 81.79 |
| 7 | H3 + graph | 20 / 36.24 | 37 / 63.37 | 43 / 72.50 | 45 / 75.45 | 47 / 78.39 | 49 / 81.35 |
| 7 | H3 + graph + pricing | 28 / 49.92 | 41 / 70.33 | 47 / 79.33 | 49 / 82.26 | — | — |

## Interpretation

The primary comparison is H3 with graph and pricing versus fixed KP with the same classifier graph. The other arms separate the effect of pricing from the execution change. Energy integrates sampled RTX 5080 board power during training. Setup, profiling and evaluation are excluded. Peak memory is allocated PyTorch memory. PMAC is the estimated operation count using the earlier H3 convention.

Each complete row passed schedule, operation count, source hash, KP feedback, initialization and order checks. Deterministic short trajectories verify the implementation. Full training uses the original nondeterministic GPU settings. Seed 7 was used during H3 development. Results are exploratory.

The price calibration uses 18 active-step windows on the original adaptive execution path. It excludes the no-update and fixed branches. The dimensionless curve is transferred to the graph version and short batches. It estimates a shared incremental cost and does not claim exact instantaneous joules. See [price.json](price.json) and [profile.json](profile.json).
