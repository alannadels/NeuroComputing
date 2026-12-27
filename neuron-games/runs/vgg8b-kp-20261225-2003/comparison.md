# VGG8B · CIFAR-10 · feedback experiments

**13 of 13 new 50-epoch trials completed.** Two previously completed batch-32 trials provide the BP and fixed-KP references. All runs use seed 7. Live energy and MACs are cumulative. Test scores appear at completion.

## Accuracy and cost

| Batch and method | Epoch | Test % | Validation % | GPU kJ | PMAC | Peak MiB | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 · Fixed KP, full classifier | 50/50 | 92.22 | 92.84 | 81.44 | 3.916 | 399.5 | 317.2 |
| 32 · BP | 50/50 | 93.31 | 93.18 | 111.01 | 6.400 | 492.8 | 412.1 |
| 32 · B · feedback clock | 50/50 | 92.07 | 92.42 | 83.20 | 3.916 | 399.5 | 324.8 |
| 32 · B · forward decay | 50/50 | 91.52 | 91.40 | 83.80 | 3.916 | 399.5 | 329.1 |
| 32 · B · both clocks | 50/50 | 91.23 | 91.84 | 82.99 | 3.916 | 399.5 | 327.1 |
| 32 · BP, matched forward decay | 50/50 | 92.59 | 93.20 | 111.44 | 6.400 | 492.8 | 413.2 |
| 32 · B · adaptive alignment | 50/50 | 91.89 | 92.12 | 82.89 | 3.916 | 407.8 | 325.6 |
| 32 · B · initialization only | 50/50 | 91.88 | 92.54 | 82.61 | 3.916 | 407.8 | 320.6 |
| 32 · C · learned verification | 50/50 | 91.71 | 92.70 | 91.24 | 3.867 | 431.1 | 385.9 |
| 32 · C · zero predictor | 50/50 | 91.44 | 91.92 | 83.27 | 3.833 | 409.3 | 332.7 |
| 32 · A · local readouts | 50/50 | 78.98 | 79.42 | 68.10 | 3.052 | 358.0 | 333.2 |
| 128 · Fixed KP, full classifier | 50/50 | 91.27 | 91.62 | 68.11 | 3.916 | 662.1 | 264.9 |
| 128 · BP | 50/50 | 92.40 | 92.86 | 105.88 | 6.400 | 1135.2 | 414.7 |
| 32 · Symmetric, fixed rows | 50/50 | 91.98 | 92.56 | 79.82 | 3.916 | 371.8 | 311.8 |
| 32 · Full-participation KP | 50/50 | 93.43 | 94.08 | 114.96 | 6.400 | 513.8 | 431.8 |

## Energy to reach a validation target

Each entry shows the first qualifying epoch and cumulative training kJ using the trailing three-epoch mean. A miss means 50 complete epochs fell short.

| Batch and method | 90% | 91.5% | 92% | 92.5% |
| --- | --- | --- | --- | --- |
| 32 · Fixed KP, full classifier | 46 / 74.95 | 49 / 79.81 | 50 / 81.44 | miss |
| 32 · BP | 40 / 88.85 | 44 / 97.72 | 46 / 102.15 | 48 / 106.58 |
| 32 · B · feedback clock | 47 / 78.25 | 49 / 81.55 | 50 / 83.20 | miss |
| 32 · B · forward decay | 41 / 68.82 | 49 / 82.14 | miss | miss |
| 32 · B · both clocks | 38 / 63.10 | 45 / 74.69 | miss | miss |
| 32 · BP, matched forward decay | 29 / 64.52 | 37 / 82.38 | 39 / 86.85 | 41 / 91.32 |
| 32 · B · adaptive alignment | 47 / 77.95 | 49 / 81.24 | miss | miss |
| 32 · B · initialization only | 46 / 76.01 | 49 / 80.96 | 50 / 82.61 | miss |
| 32 · C · learned verification | 47 / 85.77 | 50 / 91.24 | 50 / 91.24 | miss |
| 32 · C · zero predictor | 48 / 79.95 | 50 / 83.27 | miss | miss |
| 32 · A · local readouts | miss | miss | miss | miss |
| 128 · Fixed KP, full classifier | 41 / 55.94 | 48 / 65.41 | miss | miss |
| 128 · BP | 29 / 61.53 | 35 / 74.22 | 39 / 82.66 | 42 / 88.96 |
| 32 · Symmetric, fixed rows | 46 / 73.47 | 49 / 78.23 | 50 / 79.82 | miss |
| 32 · Full-participation KP | 39 / 89.69 | 45 / 103.48 | 46 / 105.78 | 47 / 108.08 |

## Batch-32 decomposition

* Feedback change alone moved test accuracy by -0.15 percentage points. With forward decay also normalized the feedback effect was -0.29 points.
* Forward decay alone moved KP by -0.70 points and BP by -0.72 points.
* The gap from KP to BP was -1.09 points with the original clocks and -1.36 with the matched clocks.
* The two-factor interaction was -0.14 points. Single-run differences can reflect training noise.

## Batch size

Fixed KP minus BP was -1.09 points at 32 and -1.13 at 128. The larger batch used the batch-32 profile scaled to the actual batch length.

## Option B

The mismatch cap activated 7 times across the seven feedback tensors, including initialization. Counts in network order were 1, 1, 1, 1, 1, 1, 1.

## Option C

Realized verification consumed 90.31% of the available KP transport MACs on the retained rows. Full calibration checks are included. Predictor and probe MACs totaled 0.0348 PMAC. Skipped KP transports saved 0.0838 PMAC before those overheads.

| Receiving layer | Eligible | Verified | Actual % | p% at 1 | p% at 10 | p% at 25 | p% at 50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Conv1 | 813660 | 549129 | 67.49 | 63.32 | 65.12 | 63.32 | 65.12 |
| Conv2 | 941351 | 941351 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Conv3 | 966904 | 954429 | 98.71 | 100.00 | 100.00 | 100.00 | 100.00 |
| Conv4 | 969990 | 969072 | 99.91 | 100.00 | 100.00 | 100.00 | 100.00 |
| Conv5 | 970908 | 970908 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Conv6 | 1001249 | 1001249 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Hidden linear | 2250000 | 2250000 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

The sparse baseline replayed every logged verification count and probability. Both arms use a separate identically seeded generator for row selection.

## Protocol

* All 45,000 training examples participate in the forward pass. Validation uses 5,000 examples and final test uses 10,000. Initialization, image order, SGD momentum 0.9 and the 0.1 cosine schedule are paired. The augmentation generator has the same seed. Batch shape can change individual random crops. CUDA kernels can be nondeterministic.
* The fixed schedule comes from a previous batch-32 run with a full classifier. The same nested activation prefixes are used for all batch-32 sparse learning comparisons. Full KP and dense BP use all rows. The earlier five-epoch pilot is excluded.
* The original per-step multiplier is 0.9999. A normalized clock uses 0.9999 to the power of actual batch length divided by 128. This handles a short final batch by fractional exposure. Separating the clocks and capping the weight mismatch require access to the forward weights. The diagnostic is not evidence of a biologically local rule.
* A learns seven local readouts, fits each on the training labels and projects the signed network residual through them. B tests clock changes and a relative feedback mismatch cap of 1 checked every 4,096 examples. C uses seven local maps trained on verified messages, a shared verification budget of 90% of retained feedback MACs, a 5% probability floor, and full calibration every 32 updates. A random-sign projection estimates per-row squared weight-update discrepancy. The target concerns verification only. Activation retention remains fixed.
* GPU energy covers training via NVML. Timed work excludes validation, test and epoch-end logging. Peak allocated MiB includes the resident training set. PMACs count affine operations and explicit controller work, with normalization, indexing and optimizer updates omitted. The reused baselines were timed in a different session.
* This is an exploratory single-seed comparison. The data do not estimate cross-seed uncertainty. The test set has been inspected in prior development.
