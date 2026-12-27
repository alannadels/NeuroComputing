# Testing confidence-weighted KP updates on frozen VGG8B states

CIFAR-10, batch 32, seed 7. These are local update diagnostics. No validation or test examples were used for measurement. No new 50-epoch model was trained.

## Update error with 12 retained rows out of 32

The target is the full KP mean on the same batch. Subtract the previous normalized momentum h from both the target and the retained proposal. The error is the sum of squared differences divided by the sum of squared target innovations across 64 evaluation batches, averaged equally across seven groups. Zero is exact. Returning memory alone gives one. Projection measures the component along the target innovation relative to its squared norm. It is not cosine similarity.

| State | Raw | H1 gain | k/B | Finite batch gain | Projection H1 | Projection k/B |
| --- | --- | --- | --- | --- | --- | --- |
| initial | 1.6039 | 0.9873 | 0.6777 | 0.6779 | 0.0065 | 0.3258 |
| dense2 | 1.1974 | 0.7954 | 0.6069 | 0.5932 | 0.1236 | 0.3367 |
| h1a2 | 1.1974 | 0.7954 | 0.6069 | 0.5932 | 0.1236 | 0.3367 |
| dense216 | 1.5663 | 0.9494 | 0.6513 | 0.6508 | 0.0286 | 0.3427 |
| h1a216 | 1.5717 | 0.7703 | 0.6202 | 0.9129 | 0.5984 | 0.3681 |
| dense50 | 1.381 | 0.99 | 0.695 | 0.6948 | 0.0051 | 0.2868 |
| h1a50 | 1.6891 | 0.8797 | 0.6991 | 0.7075 | 0.0691 | 0.3182 |

With gain a, the local gradient estimate is h + a (g_k − h). H1 uses kS/(kS + N), with signed S clipped after smoothing. The finite batch comparison uses a + (1 − a) k/B. It accounts for shared examples in a sample and the full-batch target under an independent additive noise model. The k/B control also interpolates from h. The raw proposal uses a = 1.

## Does marginal utility identify where more traces help?

For adjacent diagnostic counts, compare U(k2) − U(k1) using U(k) = kS²/(kS+N) to the actual drop in held-out squared error. S and N are held fixed at the smaller count for both gains. The table counts how often the predicted best group gave the largest improvement among seven groups. The next comparison instead ranks the actual improvement under simple k/B interpolation. Both rankings use absolute error reductions. These comparisons do not account for nested path costs.

| State | Best group with H1 | Best group with k/B | Zero predicted benefit, k/B improved |
| --- | --- | --- | --- |
| initial | 1 / 7 | 0 / 7 | 19 / 19 |
| dense2 | 6 / 7 | 4 / 7 | 1 / 5 |
| h1a2 | 6 / 7 | 4 / 7 | 1 / 5 |
| dense216 | 6 / 7 | 4 / 7 | 12 / 12 |
| h1a216 | 7 / 7 | 6 / 7 | 5 / 7 |
| dense50 | 3 / 7 | 1 / 7 | 18 / 18 |
| h1a50 | 7 / 7 | 0 / 7 | 13 / 13 |

## First-layer gradient norm at startup

This second replay forced every recorded stage count. Four measurements use the same weights and identical forward logits before the recorded update. Full KP uses all labels. Prefix uses only the first k examples through the existing sparse path. Padded uses only those k labels but transports credit through all 32 examples. Corrected keeps the sparse path and changes only the divisor for BatchNorm backward reductions. It is equivalent locally to zero-padding omitted drives then keeping the first k output drives.

| Step | k | Full KP | Prefix | Padded | Corrected |
| --- | --- | --- | --- | --- | --- |
| 39 | 1 | 0.3266 | 1.4892 | 2.4195 | 2.4441 |
| 40 | 2 | 1.2869 | 7.4284 | 5.7216 | 5.2622 |
| 41 | 3 | 8.9746 | 1.5778 | 4.4043 | 6.1252 |
| 42 | 3 | 12.0117 | 111.364 | 115.5711 | 132.4895 |
| 43 | 2 | 2.6015 | 2.7374 | 22.3812 | 104.5252 |
| 44 | 2 | 2.0061 | 4.2523 | 7.8429 | 28.5053 |
| 45 | 3 | 3.1213 | 17534.498 | 9.6907 | 6.0038 |
| 46 | 7 | 0.0241 | 0.0582 | 0.0615 | 0.0514 |

## Testing the BatchNorm change across frozen batches

Each cell compares the raw prefix error with the corrected prefix error under the same metric as above. The paired forward outputs are unchanged. The last column is the number of evaluation batches where the correction lowered total squared error at k = 4.

| State | k=1 | k=2 | k=4 | k=12 | k=24 | Lower error at k=4 |
| --- | --- | --- | --- | --- | --- | --- |
| initial | 98.5 / 44.3 | 18 / 22 | 5.92 / 9.83 | 1.6 / 2.13 | 0.343 / 0.378 | 0 / 64 |
| dense2 | 9.46e+05 / 56.2 | 2.83e+04 / 27 | 5.39 / 12.1 | 1.2 / 2.44 | 0.256 / 0.357 | 4 / 64 |
| h1a2 | 9.46e+05 / 56.2 | 2.83e+04 / 27 | 5.39 / 12.1 | 1.2 / 2.44 | 0.256 / 0.357 | 4 / 64 |
| dense216 | 1.12e+11 / 60.4 | 5.84e+05 / 35.7 | 25.1 / 15.4 | 1.57 / 2.71 | 0.306 / 0.366 | 10 / 64 |
| h1a216 | 4.02e+04 / 30.2 | 11.4 / 8.27 | 2.02 / 3.61 | 1.57 / 0.947 | 0.153 / 0.147 | 21 / 64 |
| dense50 | 50.3 / 51.7 | 9.07 / 19.4 | 3.57 / 8.01 | 1.38 / 1.99 | 0.321 / 0.362 | 1 / 64 |
| h1a50 | 1.47e+06 / 471 | 35.6 / 182 | 7.96 / 55.9 | 1.69 / 5.29 | 0.356 / 0.542 | 1 / 64 |

## Protocol and limitations

Initial means the untrained model. Dense2 and h1a2 start after two identical full updates and should be counted only once. Dense216 and h1a216 are early training replays. An exploratory free replay differed on 7 of 216 steps, so both the paired evaluation and the step comparison use the recorded masks. The step comparison was replayed separately. GPU arithmetic can differ slightly between executions. Dense50 and h1a50 load the saved epoch-50 parameters. Their checkpoints omit optimizer state, so feedback was approximated from initial discrepancy times per-layer decay and momentum was estimated over 64 separate frozen batches.

Calibration used 32 pairs of disjoint training batches with shared pre-pair memory, 2,048 sampled coordinates per affine and EMA retention 0.92. Evaluation used 64 other training batches, with every affine coordinate scored. The same batches were reused across states. Each diagnostic query uses one common prefix length across all groups. The tested counts are measurement points and impose no participation policy. BatchNorm running buffers are restored after frozen checks.

These measurements concern the KP gradient proposal before the optimizer. They cannot establish how a given training policy would change final accuracy.
