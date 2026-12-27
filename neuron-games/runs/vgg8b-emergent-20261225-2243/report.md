# Local participation in Neuron Games

VGG8B on CIFAR-10, batch 32, seed 7. The earlier comparison runs were reused. Every full trial starts from the same random initialization and uses 50 epochs of 45,000 training images. The 5,000 validation images are separate from the 10,000 test images.

## Final results

| Method | Test % | Val % | GPU kJ | PMAC | Peak MiB | Seconds | 92% rolling val, epoch / kJ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BP | 93.31 | 93.18 | 111.01 | 6.4002 | 492.84 | 412.1 | 46 / 102.15 |
| Full KP | 93.43 | 94.08 | 114.96 | 6.4002 | 513.76 | 431.8 | 46 / 105.78 |
| Fixed KP | 92.22 | 92.84 | 81.44 | 3.9164 | 399.54 | 317.2 | 50 / 81.44 |
| Previous capped rule | 86.9 | 87.54 | 80.28 | 3.9084 | 403.24 | 327.6 | miss |
| Local KP, price 1 | 93.43 | 93.68 | 111.4 | 6.0712 | 508.52 | 424.2 | 47 / 104.88 |
| Local KP, price 4 | 91.59 | 91.96 | 87.22 | 4.211 | 492.1 | 338.0 | miss |

## Five-epoch price screen

Only the cost multiplier changed. Every screen used the first five epochs of the same cosine schedule. No test set was read. Eligibility required strictly lower energy, estimated MACs and peak allocated memory than BP over five epochs. Selection maximized average validation accuracy over epochs 3–5, breaking ties by energy and then lower price.

| Price | Mean val % | kJ | PMAC | Peak MiB | Backward % | Missed limits |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 70.607 | 9.814 | 0.51 | 500.22 | 69.52 | mib |
| 4 | 63.053 | 8.361 | 0.3994 | 484.2 | 43.56 | pass |
| 8 | 49.42 | 7.127 | 0.3189 | 473.0 | 24.69 | pass |
| 16 | 43.207 | 6.625 | 0.2919 | 473.0 | 18.36 | pass |

## Local KP at price 1

Local requests represented 82.26% of full backward affine MACs. After accounting for the feedback path, actual participation was 92.28%. Across all seven groups and 70,350 steps, 0 group updates retained zero examples and 0 retained one.

| Epoch | Conv1 | Conv2 | Conv3 | Conv4 | Conv5 | Conv6 | Head | Backward % | Val % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 25.63 | 25.63 | 25.63 | 25.63 | 31.98 | 31.98 | 31.98 | 82.56 | 45.22 |
| 5 | 20.52 | 31.98 | 31.98 | 31.98 | 31.98 | 31.98 | 31.98 | 94.22 | 76.36 |
| 10 | 17.93 | 31.98 | 31.98 | 31.98 | 31.98 | 31.98 | 31.98 | 92.92 | 82.28 |
| 20 | 15.75 | 31.98 | 31.98 | 31.98 | 31.98 | 31.98 | 31.98 | 91.82 | 87.8 |
| 30 | 15.56 | 31.98 | 31.98 | 31.98 | 31.98 | 31.98 | 31.98 | 91.72 | 89.28 |
| 40 | 16.2 | 31.27 | 31.27 | 31.27 | 31.28 | 31.98 | 31.98 | 90.22 | 90.9 |
| 50 | 14.49 | 31.6 | 31.6 | 31.6 | 31.71 | 31.98 | 31.98 | 90.25 | 93.68 |

## Local KP at price 4

Local requests represented 38.2% of full backward affine MACs. After accounting for the feedback path, actual participation was 48.66%. Across all seven groups and 70,350 steps, 1926 group updates retained zero examples and 6475 retained one.

| Epoch | Conv1 | Conv2 | Conv3 | Conv4 | Conv5 | Conv6 | Head | Backward % | Val % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 13.02 | 13.02 | 13.02 | 13.02 | 17.5 | 31.98 | 31.98 | 43.42 | 40.36 |
| 5 | 4.7 | 13.91 | 13.92 | 13.92 | 19.03 | 31.98 | 31.98 | 41.71 | 67.44 |
| 10 | 4.07 | 20.39 | 20.56 | 20.56 | 21.09 | 31.98 | 31.98 | 56.8 | 74.04 |
| 20 | 2.97 | 15.49 | 15.49 | 15.49 | 15.74 | 31.98 | 31.98 | 43.34 | 83.08 |
| 30 | 3.76 | 19.28 | 19.28 | 19.28 | 19.28 | 31.98 | 31.98 | 53.34 | 83.58 |
| 40 | 3.62 | 20.72 | 20.72 | 20.72 | 20.74 | 30.97 | 31.98 | 56.88 | 86.64 |
| 50 | 4.0 | 19.89 | 19.89 | 19.89 | 19.89 | 31.44 | 31.98 | 54.98 | 91.96 |

## Learning rule

Each group estimates the squared size of individual KP innovations \(V\) and their mean innovation's squared size \(Q\). An innovation is a local per-example weight contribution minus the previous normalized SGD momentum. The two estimates use 32 sampled weight coordinates every 36 optimizer steps, with exponential smoothing of 0.92. Every decision uses past evidence only. There is no prior schedule, fixed total work limit, separate learned controller or minimum trace count. The cold start uses full KP.

The cost of adding one trace is \(c\) affine MACs, including feedback transport. The reference \(u\) is average forward MACs per example per group. With actual batch length \(B\) and cost multiplier \(\lambda\), minimize the following error and cost proxy

\[
J(p)=\frac{V}{BQ}(p^{-1}-1)+\lambda p c/u,\qquad
p^*=\min(1,\sqrt{u V/(B\lambda c Q)}).
\]

The first term is motivated by the sampling variance of an inverse-probability estimate of fixed innovations. The actual update averages retained rows, so this is a heuristic criterion. It is not an unbiasedness or convergence claim. A group without a usable scale defaults to full participation. Since \(V\ge Q\) on active observations, the formula itself favors larger probabilities in inexpensive layers. The cost reference and smoothing choices are still modeling assumptions.

Every example gets a shared uniform draw across groups. Requests are independent across examples. A cumulative maximum ensures that every earlier-layer request has the later traces needed for KP transport. The shuffled examples are stored as nested prefixes. All examples pass through the unchanged forward network. An inactive population skips its parameter step and can participate again next batch. Active layers use the frozen universal operators and ordinary momentum SGD, with feedback mirroring the actual displacement. No additional participation multiplier is applied.

GPU energy and time exclude validation and test. Peak memory is PyTorch peak allocated memory during training including resident data. PMACs count affine work and sampled probes. Optimizer, data movement, normalization and indexing costs appear in measured time and energy. The results use one seed, and CUDA kernels can vary between runs. The historical baselines were timed in other sessions.

The verification script checks initialization and minibatch order, reconstructs local probabilities from the previous recorded moments, replays the random draws and nesting, and reconciles estimated MACs. The per-step arrays are available in each run folder.
