# H2 on CIFAR-10 with VGG8B

One fresh seed-7 trial, batch 32, 50 epochs, 45,000 training examples per epoch. Historical controls were run separately. H2 matched the BP initialization, order hashes and learning rates. Differences are descriptive and do not establish statistical superiority.

| Method | Test % | Val % | GPU kJ | PMAC | Peak MiB | Training seconds |
| --- | --- | --- | --- | --- | --- | --- |
| BP | 93.31 | 93.18 | 111.01 | 6.4002 | 492.84 | 412.1 |
| Full KP | 93.43 | 94.08 | 114.96 | 6.4002 | 513.76 | 431.8 |
| Fixed KP | 92.22 | 92.84 | 81.44 | 3.9164 | 399.54 | 317.2 |
| Local KP (1) | 93.43 | 93.68 | 111.4 | 6.0712 | 508.52 | 424.2 |
| Local KP (4) | 91.59 | 91.96 | 87.22 | 4.211 | 492.1 | 338.0 |
| H1-A | 45.95 | 44.6 | 79.35 | 3.7618 | 507.35 | 316.8 |
| H2 | 92.48 | 92.76 | 116.17 | 5.2499 | 539.54 | 551.5 |

## Participation

Local affine weight updates used 46.02% of their dense MACs. Credit transport used 100%. The combined backward affine work was 72.96% of dense. Expected participation was 46.01% for local weight updates. Full transport and full forward computation together cost 4.2642 PMAC even if local updates cost nothing.

The table gives mean numbers of participating examples per local weight update. The last batch each epoch has eight examples. Biases follow their weight mask. BatchNorm retains full participation.

| Epoch | Val % | Weight % | Backward % | Conv1 | Conv2 | Conv3 | Conv4 | Conv5 | Conv6 | FC1 | FC2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 39.02 | 69.49 | 84.72 | 20.57 | 21.27 | 22.34 | 22.5 | 23.07 | 23.8 | 25.57 | 25.34 |
| 5 | 60.3 | 64.24 | 82.09 | 19.86 | 20.45 | 20.32 | 20.58 | 20.73 | 21.2 | 22.48 | 19.68 |
| 10 | 78.06 | 55.05 | 77.48 | 17.13 | 17.54 | 17.5 | 17.64 | 17.65 | 18.11 | 19.34 | 14.95 |
| 15 | 61.22 | 49.85 | 74.88 | 15.46 | 15.86 | 15.88 | 15.98 | 15.93 | 16.52 | 18.07 | 12.82 |
| 20 | 81.14 | 46.3 | 73.1 | 14.52 | 14.66 | 14.8 | 14.82 | 14.87 | 15.6 | 17.23 | 11.46 |
| 25 | 82.88 | 43.6 | 71.75 | 13.63 | 13.84 | 14.01 | 13.86 | 14.02 | 14.77 | 16.34 | 10.41 |
| 30 | 84.08 | 41.32 | 70.61 | 12.91 | 13.17 | 13.12 | 13.16 | 13.3 | 13.98 | 15.79 | 9.54 |
| 35 | 85.88 | 39.33 | 69.61 | 12.43 | 12.52 | 12.51 | 12.54 | 12.62 | 13.39 | 15.03 | 8.8 |
| 40 | 83.6 | 37.03 | 68.45 | 11.6 | 11.79 | 11.75 | 11.79 | 11.92 | 12.61 | 14.35 | 7.93 |
| 45 | 89.38 | 34.06 | 66.97 | 10.78 | 10.8 | 10.9 | 10.85 | 10.96 | 11.63 | 13.47 | 6.93 |
| 50 | 92.76 | 37.48 | 68.68 | 11.74 | 11.97 | 11.98 | 11.93 | 11.87 | 12.9 | 14.57 | 9.14 |

| Layer | Expected rows | Actual rows | Fewest rows | Most rows | Zero-row batches | One-row batches |
| --- | --- | --- | --- | --- | --- | --- |
| Conv1 | 14.331 | 14.335 | 1 | 30 | 0 | 1 |
| Conv2 | 14.583 | 14.589 | 2 | 31 | 0 | 0 |
| Conv3 | 14.657 | 14.654 | 2 | 30 | 0 | 0 |
| Conv4 | 14.715 | 14.716 | 1 | 31 | 0 | 1 |
| Conv5 | 14.842 | 14.835 | 1 | 32 | 0 | 1 |
| Conv6 | 15.418 | 15.443 | 2 | 31 | 0 | 0 |
| FC1 | 17.118 | 17.114 | 3 | 32 | 0 | 0 |
| FC2 | 11.773 | 11.77 | 1 | 32 | 0 | 9 |

## Does scoring help at matched expected work?

At each frozen state, compare the exact conditional squared error of the sampled affine gradient against independent uniform sampling with the same expected count per layer and batch. Both estimators use inverse-probability weighting and dense KP feedback. Each of 32 training batches contributes the sum of squared individual gradient norms times (1/p − 1). Zero gradients contribute zero. Ratios below one favor H2. The final feedback weights are approximated by decaying the initial feedback discrepancy over 70,350 steps. This check measures sampling variance, not end-to-end accuracy.

| Layer | H2 / uniform, initial | H2 / uniform, final |
| --- | --- | --- |
| Conv1 | 0.6341 | 0.0961 |
| Conv2 | 0.6536 | 0.134 |
| Conv3 | 0.6472 | 0.1195 |
| Conv4 | 0.6587 | 0.1077 |
| Conv5 | 0.6599 | 0.0997 |
| Conv6 | 0.6761 | 0.1087 |
| FC1 | 0.7004 | 0.1536 |
| FC2 | 0.762 | 0.0338 |
| Pooled | 0.6618 | 0.1114 |

## Verification

The training runner checked every example probability against the layer RMS and every realized count against the random draws before discarding the full row logs. The retained schedule and expected counts were checked again against all epoch summaries. Estimated PMACs include an allowance for norms and reweighting. Runtime and energy include GPU indexing, logging transfers and memory traffic. No forward change or participation schedule was applied.

H1-A and H2 differ in both credit transport and sample selection. Their accuracy difference cannot isolate either mechanism. Full KP and fixed KP give useful reference points but do not replace matched-mask controls.
