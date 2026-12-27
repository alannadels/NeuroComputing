# H3 versus BP and fixed KP

One fresh H3 trial on VGG8B and CIFAR-10. All three runs used batch 32, seed 7, the same initial parameters, the same 50 image-order hashes and the same cosine learning rates. BP and fixed KP are previously completed controls. A single seed and separate GPU sessions limit conclusions about small differences.

| Method | Test % | Val % | GPU kJ | PMAC | Peak MiB | Seconds | Avg W | Backward % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BP | 93.31 | 93.18 | 111.01 | 6.4002 | 492.84 | 412.1 | 269.4 | 100.0 |
| Fixed KP | 92.22 | 92.84 | 81.44 | 3.9164 | 399.54 | 317.2 | 256.7 | 41.75 |
| H3 | 93.54 | 93.58 | 88.72 | 4.0724 | 505.03 | 363.6 | 244.0 | 45.41 |

## Changes relative to the controls

| H3 minus | Test points | kJ | PMAC | MiB | Seconds |
| --- | --- | --- | --- | --- | --- |
| BP | 0.23 | -22.29 | -2.3278 | 12.18 | -48.51 |
| Fixed KP | 1.32 | 7.28 | 0.1561 | 105.48 | 46.35 |

## Energy to validation targets

The first epoch at which the mean validation accuracy over three consecutive epochs reached the target. Entries show epoch and cumulative GPU kJ. The final test set was evaluated only after training.

| Target | BP | Fixed KP | H3 |
| --- | --- | --- | --- |
| 85% | 15 / 33.25 | 33 / 53.81 | 14 / 27.13 |
| 90% | 40 / 88.85 | 46 / 74.95 | 39 / 70.68 |
| 91% | 42 / 93.29 | 48 / 78.19 | 45 / 80.48 |
| 92% | 46 / 102.15 | 50 / 81.44 | 46 / 82.10 |
| 93% | 50 / 111.01 | Missed | 49 / 87.01 |

## Emergent participation

H3 selected 1,018,986 of 2,250,000 examples (45.29%) for all six convolutional layers. Classifier participation stayed full. Of 70,350 steps, 0 selected no examples and 0 selected one. The final batch of each epoch had eight examples.

| Epoch | BP val % | Fixed KP val % | H3 val % | H3 mean rows | H3 conv % | H3 kJ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 45.3 | 38.2 | 46.06 | 23.86 | 74.61 | 1.93 |
| 5 | 76.66 | 62.88 | 76.82 | 18.8 | 58.79 | 10.07 |
| 10 | 84.48 | 69.64 | 83.68 | 16.43 | 51.38 | 19.72 |
| 15 | 86.16 | 75.96 | 83.36 | 15.22 | 47.59 | 28.95 |
| 20 | 87.78 | 81.68 | 86.36 | 14.17 | 44.29 | 37.89 |
| 25 | 88.88 | 83.7 | 86.82 | 13.79 | 43.11 | 46.7 |
| 30 | 89.68 | 81.96 | 88.58 | 13.18 | 41.22 | 55.42 |
| 35 | 89.76 | 86.66 | 89.82 | 12.48 | 39.02 | 63.98 |
| 40 | 90.54 | 87.78 | 90.22 | 12.01 | 37.54 | 72.34 |
| 45 | 92.12 | 89.94 | 92.64 | 11.25 | 35.19 | 80.48 |
| 50 | 93.18 | 92.84 | 93.58 | 13.39 | 41.88 | 88.72 |

## Implementation and verification

The shared-path implementation from the frozen pilot was used unchanged. The classifier sends KP credit for all examples. At its input boundary, each example is admitted with probability equal to its feature norm times the returning signal norm divided by the batch RMS of those products, capped at one. The signed message is scaled by the inverse probability once. All convolutional weight and feedback operations reuse the same selected examples. BatchNorm still couples examples, so exact unbiasedness through the network is not assumed.

Momentum SGD used a starting learning rate of 0.1 and momentum 0.9. KP mirrored optimizer displacements with decay 0.0001 per step. Initial parameters, dense classifier participation, the logged counts, source hashes, and the final KP feedback differences were checked. All three runs used 45,000 training examples, 5,000 validation examples and 10,000 test examples.

GPU energy integrates sampled board power during training only. Peak memory is maximum PyTorch allocation during training. The MAC estimate counts forward and backward affine operations. H3 additionally includes the norm and weighting allowance. Indexing, memory movement and kernel overhead are reflected in energy and time. The fixed control replays predefined layer-specific prefixes with full classifier updates. H3 retains the full forward eligibility state before selecting rows.

Control directories relative to the repository root

- BP — `neuron-games/runs/vgg8b-v1-ablations-20261225-132003/b32_s7_bp`
- Fixed KP — `neuron-games/runs/vgg8b-v3-20261225-150811/fixed_head`
- H3 — `neuron-games/runs/vgg8b-h3-20261226-1430/b32_s7_h3`
