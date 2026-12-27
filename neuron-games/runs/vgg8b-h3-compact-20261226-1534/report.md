# H3 execution experiment

VGG8B on CIFAR-10 with batch 32, seed 7 and 50 epochs. Both optimized runs trained from the same initialization as the four previously measured controls. The q=3 run preceded q=2. Each epoch used 45,000 training examples and 5,000 validation examples. Each final model was evaluated on the 10,000 test examples.

## Matched results

| Method | Test % | Val % | Last 3 val % | GPU kJ | PMAC | Peak MiB | Seconds | Mean W | ms/step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BP | 93.31 | 93.18 | 93.1 | 111.01 | 6.4002 | 492.84 | 412.1 | 269.4 | 5.857 |
| Fixed KP | 92.22 | 92.84 | 92.48 | 81.44 | 3.9164 | 399.54 | 317.2 | 256.7 | 4.509 |
| Original q=2 | 93.54 | 93.58 | 93.38 | 88.72 | 4.0724 | 505.03 | 363.6 | 244.0 | 5.168 |
| Optimized q=2 | 93.05 | 93.2 | 93.03 | 86.21 | 4.1065 | 489.47 | 342.3 | 251.9 | 4.865 |
| Original q=3 | 92.99 | 93.98 | 93.82 | 84.19 | 3.7935 | 504.03 | 349.8 | 240.7 | 4.973 |
| Optimized q=3 | 93.04 | 94.1 | 93.91 | 81.27 | 3.7981 | 487.59 | 328.0 | 247.8 | 4.662 |

## Differences from the controls

Each row subtracts the listed control from the optimized result. Positive accuracy and negative resource differences favor optimized H3.

| Optimized | Control | Test points | GPU kJ | PMAC | Peak MiB | Seconds | Mean W |
| --- | --- | --- | --- | --- | --- | --- | --- |
| q=2 | Original q=2 | -0.49 | -2.51 | 0.0341 | -15.56 | -21.29 | 7.83 |
| q=2 | BP | -0.26 | -24.81 | -2.2937 | -3.38 | -69.79 | -17.54 |
| q=2 | Fixed KP | 0.83 | 4.77 | 0.1902 | 89.92 | 25.07 | -4.86 |
| q=3 | Original q=3 | 0.05 | -2.93 | 0.0046 | -16.43 | -21.84 | 7.11 |
| q=3 | BP | -0.27 | -29.74 | -2.6022 | -5.25 | -84.07 | -21.63 |
| q=3 | Fixed KP | 0.82 | -0.17 | -0.1183 | 88.05 | 10.79 | -8.96 |

## Paired test comparison

The two count columns show how often each model was correct when the other missed the same image. The approximate 95% interval uses the sample standard deviation of the per-image difference in correctness divided by the square root of 10,000, with a normal multiplier of 1.96. These descriptive intervals condition on the saved models. They omit training-seed variation and multiple-comparison adjustment.

| Model | Control | Model only | Control only | Test points | Lower | Upper |
| --- | --- | --- | --- | --- | --- | --- |
| Optimized q=2 | BP | 231 | 257 | -0.26 | -0.693 | 0.173 |
| Optimized q=2 | Fixed KP | 308 | 225 | 0.83 | 0.378 | 1.282 |
| Optimized q=2 | Original q=2 | 206 | 255 | -0.49 | -0.911 | -0.069 |
| Optimized q=3 | BP | 232 | 259 | -0.27 | -0.704 | 0.164 |
| Optimized q=3 | Fixed KP | 305 | 223 | 0.82 | 0.37 | 1.27 |
| Optimized q=3 | Original q=3 | 243 | 238 | 0.05 | -0.38 | 0.48 |

## Convolution participation

The classifier uses every example. Each admitted example carries a single inverse-probability weighted signal down all six convolutional layers. The learning rule still uses the product of feature and incoming KP signal norms divided by the within-batch power mean, capped at one. Neither exponent sets the number of examples.

| Method | Overall % | Epoch 1 % | Epoch 10 % | Epoch 25 % | Epoch 50 % | Steps with k of 0 or 1 |
| --- | --- | --- | --- | --- | --- | --- |
| Original q=2 | 45.29 | 74.61 | 51.38 | 43.11 | 41.88 | 0 |
| Optimized q=2 | 46.09 | 76.18 | 52.3 | 43.87 | 41.61 | 0 |
| Original q=3 | 38.73 | 72.73 | 45.92 | 36.33 | 31.48 | 4 |
| Optimized q=3 | 38.84 | 72.55 | 46.0 | 36.64 | 31.86 | 8 |

## Training energy to validation targets

First epoch and cumulative GPU kJ at a three-epoch mean validation accuracy threshold. These retrospective figures use validation only.

| Target | BP | Fixed KP | Original q=2 | Optimized q=2 | Original q=3 | Optimized q=3 |
| --- | --- | --- | --- | --- | --- | --- |
| 90% | 40 / 88.85 | 46 / 74.95 | 39 / 70.68 | 41 / 71.88 | 40 / 68.89 | 41 / 67.99 |
| 91% | 42 / 93.29 | 48 / 78.19 | 45 / 80.48 | 45 / 78.22 | 44 / 75.04 | 44 / 72.43 |
| 92% | 46 / 102.15 | 50 / 81.44 | 46 / 82.10 | 47 / 81.37 | 46 / 78.07 | 46 / 75.35 |
| 93% | 50 / 111.01 | Missed | 49 / 87.01 | 50 / 86.21 | 49 / 82.62 | 48 / 78.27 |

## Separate component timing

All variants used the same q=2 checkpoint with q=3 selection, identical training batches, frozen parameters and the same participation counts. Two windows of 384 steps per variant followed 128 warmup steps each, with the order reversed in the second pass. Means of the two windows follow. The benchmark keeps a smaller data buffer than training. Short energy windows were unstable, so compare energy using the 50-epoch runs above.

| Enabled change | ms/step | Mean peak MiB | Mean selected rows |
| --- | --- | --- | --- |
| original | 4.744 | 369.07 | 10.698 |
| selection | 4.604 | 371.76 | 10.698 |
| storage | 4.539 | 341.72 | 10.698 |
| both | 4.42 | 342.51 | 10.698 |

## Implementation and interpretation

- Selection uses a small CUDA graph to replay the original norm and probability calculation. A warp ballot preserves the order of admitted rows and applies the original credit scaling. One host wait remains for the exact convolution batch size.
- Storage uses the original numerical forward operations. It keeps one byte per pooling window for the winning position or an inactive marker. A single kernel gathers selected positions, unpools the message and gates it. Unpooled ReLUs use the selected input of the next convolution. No forward example is dropped.
- The deterministic equivalence test covers 12 updates per exponent, including short batches. It checks logits, sampled indices, probabilities, gradients on all 23 parameter tensors, BatchNorm state, momentum and KP feedback. Timed training uses the original GPU settings, where roundoff in convolution reductions can change later trajectories. A single seed cannot resolve small accuracy differences.
- The training audit checked starting weights, order hashes, learning rates, all 70,350 steps per run, PMAC accounting and final KP feedback discrepancies. MAC counts are estimates. Indexing and memory movement affect time and measured energy.
- Training energy integrates GPU board power during training epochs. Setup, graph construction, validation and test are excluded. The peak is PyTorch allocated memory, including selector scratch and excluding non-PyTorch driver memory. Fixed KP inherits its counts from NG-V1, with a dense classifier. Its cost excludes obtaining the earlier schedule. BP and fixed KP were reused from separate sessions and did not receive the H3-specific kernels.

## Run directories

- BP — `neuron-games/runs/vgg8b-v1-ablations-20261225-132003/b32_s7_bp`
- Fixed KP — `neuron-games/runs/vgg8b-v3-20261225-150811/fixed_head`
- Original q=2 — `neuron-games/runs/vgg8b-h3-20261226-1430/b32_s7_h3`
- Optimized q=2 — `neuron-games/runs/vgg8b-h3-compact-20261226-1534/b32_s7_h3_compact_q2`
- Original q=3 — `neuron-games/runs/vgg8b-h3-power-20261226-1458/b32_s7_h3_q3`
- Optimized q=3 — `neuron-games/runs/vgg8b-h3-compact-20261226-1534/b32_s7_h3_compact_q3`
