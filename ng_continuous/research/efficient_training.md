# Efficient training and Neuron Games

This appendix maps 20 primary sources to specific claims about Neuron Games (NG). It is a targeted literature review, not proof of priority. The working CNN design runs the native forward batch, saves nested example prefixes for learning, and transports teaching signals through Kolen–Pollack (KP) feedback weights. For a fixed batch order a prefix is deterministic. It represents a uniform subset only under a suitable random permutation and an allocation independent of current example identities.

## Where claims overlap most

| Proposed contribution | Closest precedent | Remaining question for NG |
|---|---|---|
| Fewer examples participate toward the input, with adaptive ratios | [VCAS, §§4–5](https://arxiv.org/pdf/2402.17227) | Can decisions made before current signals exist reduce stored state while preserving update quality? |
| Same forward, fewer saved activations and fewer backward paths | [Stochastic Backpropagation](https://arxiv.org/abs/2203.16755), [TokenTune](https://aclanthology.org/2024.emnlp-main.1202/), [TokenDrop](https://proceedings.mlr.press/v306/kim26bc.html) | What specifically improves when the unit is an entire example coupled through training-mode batch normalization? |
| Memory-constrained stochastic derivatives compared with smaller batches | [Randomized Automatic Differentiation](https://arxiv.org/abs/2007.10412) | Can NG win on measured energy and peak allocation at matched accuracy against independently tuned small-batch BP? |
| Backward normalization statistics affect training | [Moving Average Batch Normalization](https://arxiv.org/abs/2001.06838) | Can we correct conditional sampling bias while keeping native forward statistics and avoiding extra retained rows? |

## Direct sampling and path selection

1. **[Wang, Chen and Zhu, VCAS, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/56e8943ecd44b67bbea2702b9117b858-Paper-Conference.pdf).** The closest algorithmic match. Layerwise importance sampling uses activation-gradient norms to thin examples progressively in reverse. A second sampler thins data–token pairs for linear weight gradients. The method tunes sampling against additional variance relative to minibatch noise. Those current gradient norms are unavailable when NG must decide which forward tensors to retain. Compare a history-based NG policy with a variance-budget policy using the same information, then separately measure the cost of giving a backward sampler access to the full tape.

2. **[Oktay et al., Randomized Automatic Differentiation, 2021 version](https://arxiv.org/abs/2007.10412).** Randomized computation graphs can yield unbiased derivatives in exchange for variance and lower memory. The paper explicitly compares against smaller batches at a fixed memory budget. NG needs an estimator-specific analysis and a native small-batch control. KP updates generally have a different target from the exact BP gradient.

3. **[Cheng et al., Stochastic Backpropagation, CVPR 2022](https://arxiv.org/abs/2203.16755).** All forward paths run for video models. Dropping backward paths eliminates corresponding activation caches. This directly anticipates the broad memory argument for NG. Temporal redundancy within video differs from the statistical relationship among distinct images.

4. **[An In-depth Study of Stochastic Backpropagation, 2022 preprint](https://arxiv.org/abs/2210.00129).** Extends subset-based gradient computation to standard image recognition and detection, including CNNs. The study makes a CNN-only extension of path dropping a weak claim. Test the actual savings in allocated bytes because a fixed keep ratio leaves other live tensors untouched.

5. **[Jiang et al., Selective-Backprop, 2019](https://arxiv.org/abs/1910.00762).** Uses output loss to prioritize training examples for gradient computation. It supplies a useful whole-example comparator. A selector that sees current predictions cannot retroactively save early activations without retaining them, offloading them, or recomputing them.

6. **[Katharopoulos and Fleuret, Not All Samples Are Created Equal, ICML 2018](https://proceedings.mlr.press/v80/katharopoulos18a.html).** Derives a tractable bound on per-example gradient norm and estimates whether sampling saves enough variance to justify its cost. A controller should similarly pay for its own probes. An importance-sampling argument needs appropriate probabilities and weights.

7. **[Ye et al., Accelerating CNN Training by Pruning Activation Gradients, ECCV 2020](https://arxiv.org/abs/1908.00173).** Random pruning targets small activation-gradient entries in CNNs. Whole contiguous rows permit ordinary dense kernels on smaller tensors. Benchmark kernel and end-to-end time separately because element sparsity and row removal have different hardware costs.

8. **[TokenTune, EMNLP 2024](https://aclanthology.org/2024.emnlp-main.1202/).** Selects token positions whose intermediate activations survive the forward pass for use during fine-tuning. A position within an attention sequence differs from an image in a batch, but selective retention for later learning is already explicit.

9. **[Woo et al., DropBP, 2024, revised 2025](https://arxiv.org/abs/2402.17812).** Stochastically bypasses whole layers in the backward graph of residual networks, using layer sensitivity to set rates. It motivates a layer-sensitivity baseline and illustrates why skipping a residual branch has different connectivity requirements from thinning rows.

10. **[SUS backprop, 2025 preprint](https://arxiv.org/abs/2505.15080).** Samples attention interactions, bounding retained links per token and head while targeting an unbiased estimate. This is an example of treating coupling explicitly. Attention links have different structure from BN reductions, so its guarantee does not automatically apply.

11. **[Kim et al., TokenDrop, ICML 2026](https://proceedings.mlr.press/v306/kim26bc.html).** Scores token importance using residual-update magnitudes during the forward pass. Cumulative selection preserves gradient continuity across layers and delayed selection permits more informed decisions. This overlaps with nested retention and simultaneous compute and memory savings. NG’s stricter history-only allocation avoids a current-forward scoring dependency.

## Approximation error, normalization and control variates

12. **[Yan et al., Towards Stabilizing Batch Statistics in Backward Propagation of Batch Normalization, 2020](https://arxiv.org/abs/2001.06838).** Identifies two gradient-dependent batch statistics and proposes moving-average normalization for small batches. NG’s narrower problem is an asymmetric observation pattern. Full forward statistics are available, while only a sample of incoming learning signals survives. The baseline should include the native prefix reduction with full saved forward statistics.

13. **[McCandlish et al., An Empirical Model of Large-Batch Training, 2018](https://arxiv.org/abs/1812.06162).** Relates gradient noise scale to the range of useful batch sizes. A fixed global batch-size rule cannot be inferred from these findings. In NG, distinguish variability from changing the training batch and variability from thinning a fixed batch.

14. **[Johnson and Zhang, SVRG, NeurIPS 2013](https://papers.nips.cc/paper_files/paper/2013/hash/ac1dd209cbcc5e5d1c6e28598e8cbbe8-Abstract.html).** Uses a reference gradient and a paired correction on the sampled example. A genuine control variate needs a correctly centered quantity correlated with the estimation error. A smoothed controller reward provides no such guarantee for the weight update.

15. **[Defazio and Bottou, On the Ineffectiveness of Variance Reduced Optimization for Deep Learning, NeurIPS 2019](https://arxiv.org/abs/1812.04529).** Documents limitations of applying SVRG-style techniques to deep networks. Test correction quality across training stages and charge all refresh costs. A variance reduction at a frozen checkpoint does not establish faster training.

## Memory and systems controls

16. **[Chen et al., Training Deep Nets with Sublinear Memory Cost, 2016](https://arxiv.org/abs/1604.06174).** Trades recomputation for activation memory. A checkpointed BP control tests whether residual memory savings justify an approximate learning rule. Ensure replay preserves random operations and does not double-update running BN statistics.

17. **[Chen et al., ActNN, ICML 2021](https://proceedings.mlr.press/v139/chen21z.html).** Stores randomly quantized activations for BP and analyzes their effect on gradient variance. Compare the same number of retained bytes spent on fewer high-precision examples or more low-precision examples.

18. **[Liu et al., GACT, ICML 2022](https://proceedings.mlr.press/v162/liu22v.html).** Selects compression ratios per tensor from estimated gradient impact, with theory based on linearized compression error. A sensitivity-driven allocator is a stronger competitor than equal percentages across all layers.

19. **[Lin et al., On-Device Training Under 256KB Memory, 2022](https://arxiv.org/abs/2206.15472).** Co-designs sparse parameter updates and a training engine that removes unnecessary backward computation. It highlights the difference between a theoretical mask and physical removal of buffers and kernels. Its microcontroller results cannot predict desktop GPU energy.

20. **[Li et al., PRAC, ICML 2026](https://proceedings.mlr.press/v306/li26je.html).** Keeps a principal activation subspace and uses a randomized representation of the residual to target low-variance, unbiased reconstruction. For NG the analogous research question is whether cheap exact summaries plus sampled residuals outperform pure prefix storage. Unbiased reconstruction of an activation alone does not imply unbiased nonlinear learning dynamics.

## A testable opening for NG

A defensible hypothesis is that **correcting inclusion probabilities in batch-coupled learning reduces the error of prefix-based KP at fixed retained bytes, enough to improve energy to target**. The papers reviewed here establish nearby ideas. This hypothesis remains unverified.

Consider one BN channel with \(N\) examples and \(M\) spatial positions per example. Hold the full forward state and incoming signals \(g\) fixed. Write \(z\) for the normalized activation before the affine transform. For position \(i\) in example \(a\), the two subtracted means in the BN input derivative combine into

\[
C_i=\frac{1}{NM}\sum_b T_{ib},\qquad T_{ib}=\sum_{j\in b}(1+z_i z_j)g_j.
\]

Given a uniform subset \(S\) of \(k>1\) examples and \(a\in S\), the conditional inclusion probability of every other example is \((k-1)/(N-1)\). Therefore

\[
\widehat C_i=\frac{T_{ia}+\frac{N-1}{k-1}\sum_{b\in S\setminus\{a\}}T_{ib}}{NM}
\]

has the correct conditional expectation. The own-example term includes **all spatial positions**. The implementation needs per-example and aggregate sums of \(g\) and \(zg\). Keep the common loss scale fixed for this check, then test how the outer example mean is restored in the weight update. A dropped example has no reconstructed derivative in this calculation.

This local argument breaks if the incoming signals already depend on which examples survive downstream. Shared permutations across nested layers create exactly that risk. It also gives no guarantee of lower mean squared error. The corrected estimator can fluctuate even for a constant incoming signal. The first experiment should isolate one BN operator with dense incoming KP signals, sweep the keep count, and compare bias, variance and total error against the ordinary prefix kernel. Then repeat with real nested incoming signals. A useful negative control is a sample-separable operator, where the cross-example correction should have no role.

Only after a measurable improvement should allocation enter the test. Under identical forward batches compare dense BP, dense KP, fixed prefixes, shuffled schedules and a variance-budget policy with the same retention constraints as the game. Include symmetric-feedback prefix updates to separate transport from sampling. Report validation curves against optimizer steps, cumulative training energy and MACs, plus peak allocated memory. Keep small-batch BP independently tuned. Count probes, correction reductions, extra retained buffers and feedback-weight updates in measured costs. Treat misses as misses. If a fixed schedule matches the learned policy, retain the estimator result and withdraw any claim that competition helps.

