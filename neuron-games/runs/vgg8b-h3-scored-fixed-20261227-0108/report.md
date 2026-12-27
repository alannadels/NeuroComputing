# What do H3 scores buy at the same participation count?

VGG8B on CIFAR-10, seed 7, batch 32, 50 epochs. All three methods use the same classifier graph strategy, dense forward pass, KP feedback, universal learning operators, initial weights, schedule and data order. Each final model was independently evaluated on 10,000 test images.

| Method | Test % | Last 3 val % | GPU kJ | PMAC | Peak MiB | Seconds | Mean W | Conv % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform 13 | 91.85 | 92.21 | 80.54 | 3.8740 | 398.65 | 305.10 | 263.97 | 40.62 |
| H3 scores, 13 | 93.36 | 93.91 | 81.47 | 3.8740 | 446.75 | 314.38 | 259.15 | 40.62 |
| Adaptive H3 | 92.88 | 93.37 | 82.88 | 3.8820 | 498.40 | 324.79 | 255.19 | 40.81 |

## Differences at 50 epochs

| First arm | Minus | Test points | kJ | Seconds | MiB |
|---|---|---:|---:|---:|---:|
| H3 scores, 13 | Uniform 13 | +1.51 | +0.93 | +9.27 | +48.09 |
| Adaptive H3 | H3 scores, 13 | -0.48 | +1.41 | +10.41 | +51.65 |
| Adaptive H3 | Uniform 13 | +1.03 | +2.34 | +19.68 | +99.75 |

## First epoch and training kJ to each validation target

Each crossing uses the trailing three-epoch mean in a 50-epoch run. A dash indicates a miss. Only epoch 50 has a test score.

| Method | 85% | 88% | 90% | 91% | 92% | 93% |
|---|---:|---:|---:|---:|---:|---:|
| Uniform 13 | 30 / 48.31 | 43 / 69.29 | 47 / 75.72 | 48 / 77.33 | 50 / 80.54 | — |
| H3 scores, 13 | 19 / 30.84 | 32 / 52.12 | 41 / 66.82 | 44 / 71.69 | 47 / 76.59 | 49 / 79.84 |
| Adaptive H3 | 20 / 36.24 | 37 / 63.37 | 43 / 72.50 | 45 / 75.45 | 47 / 78.39 | 49 / 81.35 |

## How the comparison works

Uniform 13 keeps the first 13 rows of each shuffled 32-image batch and 3 of the final 8. H3 scores use feature norm times the norm of returning KP credit. A shared scale sets capped inclusion probabilities that sum to 13 or 3. A random ordering and a single uniform offset select exactly that many distinct rows. Each selected message receives one inverse-inclusion correction. Both fixed arms processed 914,050 convolutional examples over 70,350 steps.

The fixed count is diagnostic. Adaptive H3 uses the original cubic-mean threshold, independent Bernoulli draws and a variable count. Comparing these arms changes the count, probability normalization and dependence among draws. It cannot attribute a difference solely to count timing. The inverse correction applies to the boundary signal. Batch normalization couples selected examples deeper in the network.

The shuffled prefix can discard unused state early. Score-based selection must retain full activations until KP credit arrives. Its sample count is known in advance, so the scored fixed path avoids waiting for a GPU count. The validation suite compared 256 GPU selections with NumPy and checked 12 deterministic optimizer steps against an independent sampler. Full training follows the earlier nondeterministic GPU settings.

GPU kJ integrates training-only board power, excluding setup and evaluation. Memory reports peak PyTorch allocations. PMAC counts model products and selected scoring arithmetic. Sorting, scans, sampling checks and indexing are included in measured time and energy. Both controls come from earlier runs on the same RTX 5080. These exploratory results use one previously examined seed. Small differences may vary across runs.

[Source control results](../vgg8b-h3-efficiency-20261227-0018/report.md) · [Per-target data](targets.csv) · [Ten-epoch breakdown](stages.csv) · [Verification](verified.json)
