# H3 power-mean sweep

VGG8B on CIFAR-10, batch 32, seed 7, 50 epochs. Three fresh runs used q=3, q=4 and q=1 in that order. The q=2 reference is the original RMS run. BP and fixed KP also came from earlier sessions. The validation criterion uses the final three-epoch mean. Final test scores are descriptive. The reference test result was already known.

| Method | Test % | Final val % | Three-epoch val % | GPU kJ | PMAC | MiB | Seconds | Avg W | Backward % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BP | 93.31 | 93.18 | 93.1 | 111.01 | 6.4002 | 492.84 | 412.1 | 269.4 | 100.0 |
| Fixed KP | 92.22 | 92.84 | 92.48 | 81.44 | 3.9164 | 399.54 | 317.2 | 256.7 | 41.75 |
| q=1 | 93.45 | 93.62 | 93.633 | 98.46 | 4.6869 | 507.51 | 390.9 | 251.9 | 59.82 |
| q=2 | 93.54 | 93.58 | 93.38 | 88.72 | 4.0724 | 505.03 | 363.6 | 244.0 | 45.41 |
| q=3 | 92.99 | 93.98 | 93.82 | 84.19 | 3.7935 | 504.03 | 349.8 | 240.7 | 38.87 |
| q=4 | 92.73 | 92.9 | 92.7 | 82.79 | 3.7359 | 507.51 | 347.0 | 238.6 | 37.52 |

The lowest-energy H3 setting meeting BP’s 93.10% three-epoch validation mean was q=3.

## What fixed KP uses

The fixed KP arm uses a replay interface. We reconstructed its counts from the earlier NG-V1 run. On complete batches the construction distributes each layer’s total over the horizon using integer rounding and a shared random ordering. The short batches preserve the source counts. Classifier participation was set to full. All 70,350 steps matched across the seven columns. The earlier controller determined the totals indirectly. There was no online participation adaptation and the energy to obtain those totals is excluded.

## H3 participation

Only the power-mean exponent changes. Admission probability is min(1, score / power mean), using the product of feature norm and returning KP signal norm. The classifier stays dense. The selected rows carry signed messages through all six convolutions after a single inverse-probability correction. Higher q gives no larger probabilities for fixed scores. Model trajectories change the scores.

| Exponent | Total conv % | Epoch 1 % | Epoch 10 % | Epoch 25 % | Epoch 50 % | Minimum k | Steps with k of 0 or 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| q=1 | 59.73 | 81.42 | 61.37 | 57.42 | 61.42 | 4 | 0 |
| q=2 | 45.29 | 74.61 | 51.38 | 43.11 | 41.88 | 3 | 0 |
| q=3 | 38.73 | 72.73 | 45.92 | 36.33 | 31.48 | 1 | 4 |
| q=4 | 37.38 | 69.02 | 45.4 | 35.21 | 27.72 | 1 | 19 |

## Energy to validation targets

Each cell gives the first epoch and cumulative training energy in kJ at which a three-epoch mean met the target.

| Target | BP | Fixed KP | q=1 | q=2 | q=3 | q=4 |
| --- | --- | --- | --- | --- | --- | --- |
| 90% | 40 / 88.85 | 46 / 74.95 | 40 / 79.15 | 39 / 70.68 | 40 / 68.89 | 44 / 73.87 |
| 91% | 42 / 93.29 | 48 / 78.19 | 43 / 84.90 | 45 / 80.48 | 44 / 75.04 | 47 / 78.31 |
| 92% | 46 / 102.15 | 50 / 81.44 | 46 / 90.65 | 46 / 82.10 | 46 / 78.07 | 49 / 81.27 |
| 93% | 50 / 111.01 | Missed | 49 / 96.49 | 49 / 87.01 | 49 / 82.62 | Missed |

## Power and runtime

| Arm | First 10 epochs kJ | Next 20 kJ | Last 20 kJ | ms/step | J/step |
| --- | --- | --- | --- | --- | --- |
| BP | 22.18 | 44.46 | 44.37 | 5.857 | 1.578 |
| Fixed KP | 16.24 | 32.69 | 32.51 | 4.509 | 1.158 |
| q=1 | 20.54 | 39.23 | 38.68 | 5.557 | 1.4 |
| q=2 | 19.72 | 35.7 | 33.31 | 5.168 | 1.261 |
| q=3 | 19.13 | 33.92 | 31.15 | 4.973 | 1.197 |
| q=4 | 19.12 | 33.16 | 30.51 | 4.932 | 1.177 |

## Separate GPU execution profile

All exponents were applied to the same frozen q=2 final model and feedback tensors, using 64 pre-augmented training batches. Each time averages two reverse-order windows of 256 steps after 64 warmups. The online column uses ordinary H3. Cached replays the same example indices and probabilities for free. Prefix uses the same counts as contiguous prefixes and omits dynamic selection and reweighting. This last control changes which examples are used and how the classifier message is computed. It measures execution cost only.

| Arm | Mean k | Online ms | Cached ms | Prefix ms | Online minus cached ms |
| --- | --- | --- | --- | --- | --- |
| q=1 | 19.75 | 5.54 | 5.221 | 5.221 | 0.319 |
| q=2 | 13.93 | 5.023 | 4.707 | 4.622 | 0.315 |
| q=3 | 10.8 | 4.727 | 4.413 | 4.278 | 0.314 |
| q=4 | 9.26 | 4.569 | 4.216 | 4.108 | 0.353 |

CUDA events in a separate instrumented pass include stream idle time and instrumentation overhead. Intervals are in milliseconds. The compaction interval includes the data-dependent index operation.

| Arm | Forward | Head | Score and draw | Compact | Rescale | Conv and gathers | Optimizer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| q=1 | 1.7676 | 0.136 | 0.0687 | 0.1072 | 0.0678 | 2.9252 | 0.5157 |
| q=2 | 1.8163 | 0.1412 | 0.0814 | 0.1079 | 0.0609 | 2.3442 | 0.5344 |
| q=3 | 1.8019 | 0.1504 | 0.1034 | 0.1108 | 0.0563 | 2.0125 | 0.5256 |
| q=4 | 1.8145 | 0.1311 | 0.0986 | 0.11 | 0.0553 | 1.8622 | 0.5238 |

## Verification

Checked identical initial weights, image order hashes, cosine learning rates and training split size across the runs. Reconstructed estimated MACs from layer costs and actual counts. Verified finite model and momentum tensors and the KP feedback discrepancy in all seven feedback matrices. Estimated PMAC includes the same small scoring allowance for each q. Exact power-function overhead, indexing and data movement appear in runtime and energy. The logged energy integrates GPU board power during training only. Peak memory is PyTorch allocated memory. Devices and software versions matched, but one seed and separate measurement sessions limit comparisons of small differences.

Local experiment folders

- BP — `neuron-games/runs/vgg8b-v1-ablations-20261225-132003/b32_s7_bp`
- Fixed KP — `neuron-games/runs/vgg8b-v3-20261225-150811/fixed_head`
- q=1 — `neuron-games/runs/vgg8b-h3-power-20261226-1458/b32_s7_h3_q1`
- q=2 — `neuron-games/runs/vgg8b-h3-20261226-1430/b32_s7_h3`
- q=3 — `neuron-games/runs/vgg8b-h3-power-20261226-1458/b32_s7_h3_q3`
- q=4 — `neuron-games/runs/vgg8b-h3-power-20261226-1458/b32_s7_h3_q4`
