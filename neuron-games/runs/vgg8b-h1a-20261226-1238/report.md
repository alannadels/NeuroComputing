# H1-A on VGG8B and CIFAR-10

One fresh 50-epoch run with batch 32, seed 7 and the same initialization, image order and cosine learning rates as the historical BP comparison. Every other result below is from an earlier run. Energy covers training on the GPU. The MAC estimate counts dense forward affine work, executed backward affine work and probes. Memory is peak PyTorch allocation.

| Method | Test % | Val % | kJ | PMAC | MiB | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| BP | 93.31 | 93.18 | 111.01 | 6.4002 | 492.84 | 412.1 |
| Full KP | 93.43 | 94.08 | 114.96 | 6.4002 | 513.76 | 431.8 |
| Fixed KP | 92.22 | 92.84 | 81.44 | 3.9164 | 399.54 | 317.2 |
| Local KP (1) | 93.43 | 93.68 | 111.4 | 6.0712 | 508.52 | 424.2 |
| Local KP (4) | 91.59 | 91.96 | 87.22 | 4.211 | 492.1 | 338.0 |
| H1-A | 45.95 | 44.6 | 79.35 | 3.7618 | 507.35 | 316.8 |

## Participation

Across 70,350 minibatches, local requests represented 21.529% of full backward affine MACs. Nested feedback paths increased actual execution to 38.125%. 322 batches had no plasticity update at any layer. All examples still took part in the forward pass and BatchNorm statistics.

| Epoch | Val % | Backward % | Conv1 | Conv2 | Conv3 | Conv4 | Conv5 | Conv6 | Head | Batches without updates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 9.8 | 9.68 | 3.1 | 3.1 | 3.1 | 3.1 | 3.1 | 3.1 | 3.1 | 97 |
| 2 | 9.8 | 10.31 | 3.3 | 3.3 | 3.3 | 3.3 | 3.3 | 3.3 | 3.3 | 57 |
| 5 | 9.84 | 9.63 | 3.08 | 3.08 | 3.08 | 3.08 | 3.08 | 3.08 | 6.92 | 38 |
| 10 | 13.82 | 56.84 | 12.26 | 19.32 | 19.32 | 19.32 | 19.32 | 19.32 | 19.32 | 0 |
| 15 | 15.24 | 21.29 | 1.93 | 2.4 | 9.84 | 9.84 | 9.97 | 10.23 | 10.48 | 4 |
| 20 | 18.48 | 42.23 | 12.98 | 13.36 | 13.52 | 13.71 | 14.06 | 14.06 | 14.29 | 0 |
| 25 | 13.8 | 69.23 | 10.12 | 24.42 | 24.42 | 24.49 | 24.49 | 24.49 | 24.76 | 0 |
| 30 | 11.64 | 43.94 | 10.33 | 12.62 | 14.99 | 16.04 | 16.04 | 16.04 | 16.04 | 0 |
| 35 | 31.8 | 57.94 | 15.72 | 19.05 | 19.08 | 19.08 | 19.08 | 19.08 | 19.08 | 0 |
| 40 | 31.76 | 41.6 | 12.3 | 13.49 | 13.49 | 13.51 | 13.51 | 13.51 | 13.58 | 1 |
| 45 | 27.24 | 54.06 | 15.26 | 17.62 | 17.7 | 17.7 | 17.7 | 17.7 | 17.7 | 0 |
| 50 | 44.6 | 36.24 | 6.69 | 12.17 | 12.47 | 12.81 | 12.81 | 12.81 | 12.81 | 0 |

Counts above are examples per minibatch averaged over each epoch. The last batch in each epoch contains eight examples.

| Group | Mean requested | Mean executed | Zero rows (steps) | One row (steps) | Nonpositive signal % after startup | Missed pair % of steps after startup |
| --- | --- | --- | --- | --- | --- | --- |
| Conv1 | 8.43 | 8.43 | 8295 | 3192 | 21.24 | 12.9 |
| Conv2 | 7.99 | 11.54 | 3826 | 2069 | 22.93 | 6.09 |
| Conv3 | 6.35 | 12.9 | 561 | 1445 | 28.04 | 1.43 |
| Conv4 | 6.48 | 13.81 | 431 | 1202 | 30.55 | 0.92 |
| Conv5 | 4.54 | 13.89 | 384 | 1173 | 27.08 | 0.87 |
| Conv6 | 4.4 | 13.92 | 373 | 1143 | 17.4 | 0.82 |
| Head | 5.51 | 14.29 | 322 | 943 | 21.7 | 0.72 |

## What was tested

The numerical forward pass, frozen universal operators and KP optimizer are unchanged. Confidence controls admission only. The update is still the mean over retained rows with the original learning rate. Multiplying this update by confidence again would test a different hypothesis.

Every 36 steps, each affine samples 2,048 weight coordinates on two consecutive batches. Both retained mean updates are compared with the same pre-pair normalized momentum. For residual vectors a and b with retained counts k and l, signed signal is estimated from their inner product and noise from squared distance divided by (1/k + 1/l). The projections are scaled to the parameter count. The classifier group sums both affine estimates. Both estimates have EMA retention 0.92.

After two initial full batches, probability is B times positive signal divided by B times positive signal plus noise, with zero probability for nonpositive signal. After m missed measurement pairs the probability moves back toward full participation as 1 − 0.92^m (1 − p), allowing re-entry. Common random draws are shared across layers. Nested stages must execute at least the number of rows requested upstream. There is no price, minimum count or global resource constraint.

The signal estimator assumes a common innovation and independent errors across the pair. Weights change between batches, and retained BatchNorm rows interact. The mapping from confidence to sampling probability is a hypothesis. These measurements do not identify a unique cause of any accuracy loss.

Verified all logged probabilities against past estimates, each sampled prefix against the random draws, executed counts against feedback nesting, the EMA against probe records, and total estimated MACs against execution logs.

## Final affine weight norms

The first five epochs had 7,035 minibatches. In 298 of them no stage updated. In 813 others the classifier learned from one example. In all cases the learning rate followed the same schedule as full KP. Weight norms below are measured at the final checkpoint only and cannot establish the timing or cause of divergence.

| Weight | Full KP | H1-A | Ratio |
| --- | --- | --- | --- |
| 0.weight | 36.58 | 17409.623 | 475.94 |
| 3.weight | 2.897 | 33.936 | 11.72 |
| 7.weight | 4.102 | 16.571 | 4.04 |
| 10.weight | 5.542 | 3.904 | 0.7 |
| 14.weight | 7.02 | 2.896 | 0.41 |
| 18.weight | 5.672 | 3.212 | 0.57 |
| 23.weight | 3.326 | 3.265 | 0.98 |
| 26.weight | 3.18 | 2.714 | 0.85 |

