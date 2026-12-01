# CNN backward-rule experiment context, 2026-11-30

## Objective and comparison

The goal is at least 10% lower GPU training energy than standard PyTorch backpropagation to the same validation accuracy. Our reference target for CIFAR-10 VGG8B is the first trailing three-epoch mean of at least 91.94%. Sum training energy through the crossing epoch. A missed target stays missing. Report final test accuracy and fixed-budget energy separately. GPU joules measure the device during training on one RTX 5080. Results on other devices and CNN architectures remain open.

The forward CNN is identical across arms. Dense Neuron Games uses layerwise Kolen-Pollack feedback. The original spiking MNIST experiment is historical context and reported about 26% energy savings at 97.59% versus 97.63% accuracy. Its time-stepped baseline is a different problem. See [original experiment summary](../../EXPERIMENT_SUMMARY.md).

## Experiment history

| Family | Experiment and outcome | Interpretation |
|---|---|---|
| Grouped feedback and profile | Grouped Conv2 by response similarity. Dense and similarity grouping each reached 82.16% validation in the pilot, at 17.68 and 17.58 kJ. Random groups reached 80.32%. | Reordering consumed most of the kernel saving. In the dense profile, backward took 15.19 ms per step, including 6.32 ms for convolution weight gradients and 4.81 ms for convolution feedback. |
| Selective plasticity | Conv4 periodic and activity/error weight updates after a shared two-epoch start. Dense KP reached 83.74% at 13.02 kJ over the measured segment, periodic 83.28% at 12.77 kJ, activity/error 82.86% at 12.80 kJ. Longer warm-start trial stopped. | A single-layer pilot. Subsequent main comparisons trained from scratch. |
| Hard feedback skips | Conv2 sent full feedback or skipped sending. Over three eight-epoch seeds, adaptive routing averaged 80.63% validation and 17.19 kJ, dense 81.23% and 17.50 kJ, matched random 81.29% and 17.12 kJ. | Low error magnitude still carried useful upstream updates. |
| Coarse feedback | All eligible connections select full or spatially pooled feedback. Over three 50-epoch seeds, adaptive averaged 82.33 kJ to target versus BP 82.48, dense KP 82.40 and matched random 84.58. Total adaptive energy was 106.47 kJ versus BP 109.51. | Modest fixed-budget saving, essentially flat energy to target. |
| Quarter-grid weight updates | Eight epochs with full feedback, approximating weight updates from spatial positions. Dense reached 82.66% at 17.62 kJ, fixed 74.98% at 15.79, credit-guided 75.66% at 15.83. | Enough energy leverage, substantial accuracy cost. |
| Credit-checked half-grid | Half spatial grid when direction and credit agree with dense updates. Eight-epoch faithful rule reached 83.24% versus dense 84.32%. At 50 epochs and one seed, faithful needed 78.27 kJ to target, matched random 78.62, dense KP 76.04 and BP 76.60. | Accuracy recovered but savings to target did not materialize. |
| Credit for the feedback message | Compared receiver credit under full and coarse messages. Twenty-percent tolerance, seed 1, eight epochs: dynamic checks 81.80% validation at 18.59 kJ, fixed checks 83.72% at 18.41, BP 82.98% at 17.63. | Checking both messages and recomputing receiver gradients cost energy. |
| Fixed 35% message tolerance | Three eight-epoch seeds averaged 17.02 kJ and 80.01% final validation versus BP 17.57 and 80.99%. Seed 1 at 50 epochs reached target at epoch 36 at 80.28 kJ versus BP 79.15. Seed 2 interrupted by request; seed 3 never started. | On seed 1, late approvals fell to about 5% while audits continued. Fresh-batch paired diagnostics are archived separately from training energy. |
| Half-batch filter gradients | All images receive feedback. Each convolution independently samples 64 of 128 images for its weight gradient. In a microbenchmark, median full/grid/random-half/credit-half gradient times were 4.72/3.99/3.12/9.92 ms. Eight-epoch uniform pilot reached 46.22% validation at 15.50 kJ. A fresh 50-epoch seed-1 run reached 88.44% validation, 87.40% test, 97.86 kJ; BP reached 93.52%, 92.09%, 109.98 kJ. BP already hit target at 79.15 kJ; half-batch missed it. | Recovery was real but too late for this target. The two nominal seed-1 runs differed substantially at epoch 8. Treat short single-seed accuracy cautiously. |

## Next experiments in priority order

1. Check evaluation sensitivity to BatchNorm running statistics. On a copy of the saved half-batch model, recompute only running statistics using training images and re-evaluate validation accuracy. Compare with the untouched checkpoint and dense control. This diagnoses a possible contribution to the train/evaluation gap. Any deployable recalibration would count toward energy.
2. Test one shared random subset across convolutions against independent subsets. Match image count, sampling scale, initialization and optimizer. Use paired batches to measure update alignment and fresh-batch loss before investing in eight epochs. This isolates cross-layer consistency from the variance of sampling fewer images.
3. For the earlier credit-checked routing rule, reuse the selected receiver gradient from each paired audit. First verify numerical equivalence of updates and benchmark total step time. The previous checks computed both candidate gradients and the regular pass then computed the selected one again.

The biological rationale concerns eligibility and gating of plasticity. It does not establish random image sampling, a spatial grid, or the 35% tolerance. See [He et al. on cortical eligibility traces](https://pmc.ncbi.nlm.nih.gov/articles/PMC4660261/) and [Williams and Holtmaat on gating long-term potentiation](https://pubmed.ncbi.nlm.nih.gov/30472077/).

## Evidence and reproduction

[runs.csv](runs.csv) indexes the completed result files with epoch histories. Accuracy fields are fractions and energy fields are joules. Short profiling runs and warm-start segments should be compared only with their own controls. Some families reused matched historical control results. Seed-level results, learning curves, resolved arguments, telemetry where collected, original launchers, diagnostic scripts, schedules and interrupted-run logs are in the adjacent archives. Each archive preserves the original experiments/ path. Extract from neuron-games/ in a clean checkout to restore that layout. Local model checkpoints and datasets are excluded; checkpoint-based diagnostic scripts need the corresponding training run regenerated first.

For the one-seed half-batch training reproduction, extract the half_batch_benchmark archive, then run the following command from neuron-games/ in the project environment. Select a new output directory to preserve existing records.

```sh
python experiments/half_batch_benchmark_1796107664664/pilot.py --dataset cifar10 --optimizer sgd --lr 0.1 --epochs 50 --seed 1 --arm ng --engine gametorch --run-dir experiments/half_batch_reproduction
```

The half-batch wrapper is isolated to its process. The normal CNN runner defaults to dense training. The credit-guided image selector was microbenchmarked only. The learned feedback predictor, per-channel coarse-message correction, combined coarse feedback plus weight sampling, and a second CNN architecture have not been benchmarked in this series.
