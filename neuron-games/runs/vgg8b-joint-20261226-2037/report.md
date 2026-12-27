# H3, fixed participation and projected feedback consistency

VGG8B on CIFAR-10. Fifty epochs with seeds 7, 8 and 9 on the same RTX 5080. All rows except BP 16 use batch 32. Each new trial reused the initialization, learning rates and image order of the corresponding earlier controls. The reference results come from earlier GPU sessions.

## Training outcomes

The test and GPU energy columns show mean ± sample standard deviation across seeds. Other columns are means.

| Method | Seeds | Test % | GPU kJ | PMAC | Peak MiB | Seconds | Conv % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BP 32 | 3 | 93.66 ± 0.31 | 111.01 ± 0.12 | 6.4002 | 493.27 | 411.5 | 100.0 |
| BP 16 | 3 | 93.39 ± 0.05 | 134.56 ± 0.99 | 6.4002 | 389.79 | 538.0 | 100.0 |
| Dense KP | 3 | 93.57 ± 0.04 | 108.52 ± 0.74 | 6.4002 | 487.9 | 400.0 | 100.0 |
| Fixed sym 13 | 3 | 92.25 ± 0.11 | 77.77 ± 0.54 | 3.874 | 353.24 | 295.1 | 40.62 |
| Fixed sym 16 | 3 | 92.46 ± 0.09 | 83.20 ± 0.39 | 4.2729 | 360.16 | 316.8 | 50.0 |
| Fixed KP | 3 | 92.09 ± 0.13 | 81.02 ± 0.27 | 3.874 | 389.53 | 312.9 | 40.62 |
| Random KP | 3 | 91.70 ± 0.26 | 81.57 ± 1.24 | 3.8704 | 488.48 | 317.7 | 40.54 |
| H3 symmetric | 3 | 91.67 ± 0.98 | 82.32 ± 3.37 | 4.0526 | 453.3 | 323.6 | 44.82 |
| H3 KP | 3 | 92.88 ± 0.54 | 82.32 ± 1.01 | 3.8704 | 489.18 | 331.1 | 40.54 |
| Joint KP | 3 | 92.23 ± 1.85 | 85.33 ± 4.01 | 3.9657 | 505.99 | 346.1 | 42.66 |

## Paired differences

Rows subtract the control from the first method on the same seeds. The accuracy list is in seed order. Fewer kJ, MiB or seconds favor the first method.

| Method | Control | Seed gaps (pp) | Mean pp | kJ | PMAC | MiB | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H3 KP | BP 32 | -0.27, -1.56, -0.52 | -0.78 | -28.7 | -2.5299 | -4.09 | -80.4 |
| H3 KP | Fixed sym 13 | +0.69, +0.02, +1.18 | 0.63 | 4.54 | -0.0036 | 135.94 | 36.0 |
| H3 KP | Fixed sym 16 | +0.65, -0.15, +0.76 | 0.42 | -0.88 | -0.4025 | 129.02 | 14.3 |
| H3 KP | Random KP | +1.18, +0.45, +1.92 | 1.18 | 0.75 | 0.0 | 0.7 | 13.4 |
| H3 KP | H3 symmetric | +2.03, +1.08, +0.52 | 1.21 | -0.0 | -0.1822 | 35.87 | 7.5 |
| Joint KP | H3 KP | +0.55, -2.16, -0.33 | -0.65 | 3.01 | 0.0954 | 16.81 | 15.0 |
| Joint KP | Fixed sym 16 | +1.20, -2.31, +0.43 | -0.23 | 2.13 | -0.3072 | 145.83 | 29.3 |
| Joint KP | BP 32 | +0.28, -3.72, -0.85 | -1.43 | -25.69 | -2.4345 | 12.72 | -65.4 |

## Testing the feedback interaction

At fixed participation, symmetric and KP use the same 13 shuffled rows per full batch. In adaptive H3 each arm makes its own selections. The interaction is the adaptive KP advantage over adaptive symmetric minus the fixed KP advantage over fixed symmetric. This describes whole policies. It cannot isolate the effect of feedback for identical adaptive draws.

| Seed | Fixed KP effect (pp) | Adaptive KP effect (pp) | Interaction (pp) |
| --- | --- | --- | --- |
| 7 | -0.41 | 2.03 | 2.44 |
| 8 | -0.06 | 1.08 | 1.14 |
| 9 | -0.01 | 0.52 | 0.53 |

## Energy at common validation targets

First crossing of a three-epoch rolling validation mean. A numeric entry requires every corresponding seed to reach the target. Individual results and misses are in comparison.csv. Training continued for 50 epochs.

| Method | 90% | 91% | 92% | 93% |
| --- | --- | --- | --- | --- |
| BP 32 | 89.02 kJ | 94.14 kJ | 101.49 kJ | 108.09 kJ |
| BP 16 | 129.20 kJ | 132.78 kJ | 134.56 kJ | 0/3 reached |
| Dense KP | 84.67 kJ | 91.18 kJ | 98.41 kJ | 103.47 kJ |
| Fixed sym 13 | 71.57 kJ | 75.19 kJ | 77.26 kJ | 0/3 reached |
| Fixed sym 16 | 74.90 kJ | 78.22 kJ | 80.99 kJ | 1/3 reached |
| Fixed KP | 75.08 kJ | 77.79 kJ | 79.94 kJ | 0/3 reached |
| Random KP | 78.58 kJ | 80.56 kJ | 0/3 reached | 0/3 reached |
| H3 symmetric | 76.57 kJ | 79.50 kJ | 1/3 reached | 1/3 reached |
| H3 KP | 70.93 kJ | 75.39 kJ | 79.34 kJ | 2/3 reached |
| Joint KP | 76.26 kJ | 2/3 reached | 2/3 reached | 1/3 reached |

## Is the new mechanism active?

Changed decisions compare the original H3 probability and penalized probability with the same random draws on each joint trajectory. The feedback column divides the measured final discrepancy norm by that predicted under pure KP decay. A ratio below one means the extra feedback correction reduced discrepancy.

| Seed | Changed of 2,250,000 | Changed % | Changes after epoch 10 | Feedback ratio |
| --- | --- | --- | --- | --- |
| 7 | 56 | 0.00249 | 3 | 0.98143 |
| 8 | 95 | 0.00422 | 6 | 0.97728 |
| 9 | 47 | 0.00209 | 3 | 0.98069 |

## Scope

Fixed symmetric feedback uses live forward weights for reverse credit, with no independent KP matrix. Only participation is fixed. The 16-row rule uses four of eight in tail batches. It was chosen as a neighboring resource level after seeing the original H3 and 13-row results. It has its own measured energy. The measured costs may differ. Two fixed counts cover a limited part of the possible schedules.

These are exploratory comparisons. The H3 exponent was selected during earlier seed-7 work. Three previously examined seeds on one model and dataset cannot establish generalization, equivalence or a publication outcome. The GPU figures cover training only and exclude setup and evaluation. The peak records allocated PyTorch memory. Estimated MACs include the joint matrix products.

The formulas, assumptions and numerical checks are documented in [method.md](method.md). See [energy.html](energy.html) for the interactive comparison.
