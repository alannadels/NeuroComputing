# Does adaptive KP purchase useful learning with its extra GPU work?

## What changed on VGG8B

The five fresh 50-epoch runs use CIFAR-10, batch 32, seed 7, the same shuffle and cosine learning rates, a dense forward pass and classifier, and Kolen–Pollack (KP) credit through the same six convolutional blocks. The new CUDA graph groups the dense classifier and any selection work. It still reads the realized count on the host. The graph and eager versions agree exactly on short deterministic test trajectories. Full GPU training follows the original settings and is not bitwise deterministic.

[Training results](report.md) · [First validation crossings](energy_to_accuracy.csv) · [Ten-epoch breakdown](stages.csv) · [Raw profile](profile.json)

With the graph in both arms, fixed KP used 80.54 kJ for 91.85% test accuracy. Original H3 probabilities used 82.88 kJ for 92.88%. The energy-priced arm used 83.77 kJ for 91.87%. Relative to the optimized fixed arm, unpriced H3 needs to save about 33 mJ per step across 70,350 steps to break even at 50 epochs. It already used 2.15 kJ less at the first 92% rolling validation crossing. That crossing was epoch 47, so an earlier finish is plausible. No early test scores were measured. The 50-epoch and energy-to-target questions have different answers.

**The energy price changed the learning trajectory.** At fixed scores, it can only lower admission probabilities. Across training, participation instead averaged 42.69% with the price and 40.81% without it. Even in epochs 1–10 the priced trajectory averaged 63.40% versus 60.20%. This is evidence against assuming a monotone response across training. One seed cannot identify whether the effect is systematic or the result of noisy optimization.

## What the price actually measures

For an example with classifier input $x_i$ and returning KP message $m_i$, let $r_i=\|x_i\|\|m_i\|$ and $\tau=(\mathrm{mean}\ r_i^3)^{1/3}$. H3 draws each convolutional update with probability $p_i^0=\min(1,r_i/\tau)$ and inverse-weights the message. This is the size of a rank-one proxy at the boundary. It does not measure the size of every convolutional update or its effect on future loss. Inverse weighting preserves the mean message for supported examples at the boundary. Subsequent normalization uses selected rows and couples their updates.

We measured step energy with frozen weights on this RTX 5080 in ascending and descending order, using 384 measured steps per window. The fit to 18 positive-count windows was $C(k)=0.71931+0.040487k-0.00041481k^2$ joules. The fitted intercept is an extrapolation. We excluded the special empty branch. The full-batch branch can avoid gathering, so smooth interpolation near 32 is approximate. Short windows can be sensitive to sensor lag. The fit was measured before classifier graph optimization and transferred to the graph version. Profile collection, setup and evaluation are outside the training energies.

The first rule charges a **share of variable cost**. At demand $s=\sum_i p_i^0$ it uses $(C(s)-C(0))/s$, with the fitted intercept for $C(0)$, normalized by the full-load share. The resulting price is $1+0.48777(1-s/32)$. Bids are divided by its square root before clipping at one. This is neither the cost of the next row nor a learned estimate of learning benefit. The short tail uses the same utilization curve.

A different quantity is the **expected cost of admitting one more example**, $\mathbb E[C(K_{-i}+1)-C(K_{-i})]$. Here $K_{-i}$ is the number of other participants. For the fitted quadratic it is $b+d(1+2\sum_{j\ne i}p_j)$ with linear coefficient $b$ and quadratic coefficient $d$. The model suggests roughly 29 mJ for row 14 after 13 rows. Near zero or full participation, measure the discrete branch directly. For comparing total learning per joule, count the full step cost including the forward pass. A sunk forward cost drops out only from a within-batch marginal comparison.

## Research sweep and consequences

### Backward sampling and statistical efficiency

- [Jiang et al., Selective-Backprop](https://arxiv.org/abs/1910.00762) select high-loss examples after the forward pass. This establishes prior art for backward selection. Accumulating selections into full batches would change the optimizer clock and state lifetime here.
- [Balles et al., A Negative Result on Gradient Matching for Selective Backprop](https://arxiv.org/pdf/2312.05021) found that sophisticated selection can lose to simple random and compute-matched training controls. Compare uniform versus score-driven selection at equal counts, and compare against smaller-batch BP for any broader claim.
- [Katharopoulos and Fleuret, ICML 2018](https://proceedings.mlr.press/v80/katharopoulos18a.html) assess whether variance reduction pays for importance sampling. The H3 norm product is a plausible importance score. Its value depends on how much variance it removes per joule.
- [Wang et al., VCAS, ICLR 2024](https://arxiv.org/abs/2402.17227) adapt backward sampling ratios by controlling the additional variance in their gradient estimator. This is close prior art for adaptive backward counts. Their estimator and guarantees do not transfer directly to selected-row normalization and KP.
- [McCandlish et al.](https://arxiv.org/abs/1812.06162) relate gradient noise to the largest useful batch. [Balles et al., UAI 2017](https://proceedings.mlr.press/r15/balles17a.html) couple batch adaptation and learning rate. Together these motivate scaling the value of extra credit by the current update size and noise. Neither establishes that participation should decline monotonically.
- [Gandhi et al., dependent rounding](https://www.cs.umd.edu/~srin/PDF/2005/depround-dec05.pdf) show how fixed or nearly fixed counts can coexist with meaningful inclusion probabilities. Our offline equal-count diagnostic uses randomized systematic sampling, a separate implementation with fixed size and known first-order marginals.

### Which learning signals have value?

- [Ren et al., ICML 2018](https://proceedings.mlr.press/v80/ren18a.html) use agreement with a clean validation gradient to reweight examples. We can test alignment on disjoint **training** batches offline. No test feedback enters training.
- [Mindermann et al., RHO-LOSS](https://proceedings.mlr.press/v162/mindermann22a.html) study reducible loss. A large error can reflect a hard or noisy example. The proposed diagnostic asks whether a high score predicts improvement on other examples before paying for an online predictor.
- [Hong et al., DivBS, ICML 2024](https://proceedings.mlr.press/v235/hong24c.html) account for redundancy among selected examples. Two large messages can carry nearly the same information. The proxy inner product $(x_i^\top x_j)(m_i^\top m_j)$ can test this without materializing per-example convolution gradients. Count any online Gram calculation and selection overhead.
- [Akrout et al., NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/hash/f387624df552cea2f369918c5e1e12bc-Abstract.html) study learned feedback without weight transport, including modified KP. Retain this as the feedback mechanism while testing participation separately.

### Neuroscience and systems

- [Energy efficient synaptic plasticity](https://pmc.ncbi.nlm.nih.gov/articles/PMC7082127/) models how transient changes can be accumulated before costly consolidation. [Aitchison et al.](https://www.nature.com/articles/s41593-021-00809-5) relate uncertainty to plasticity. [Malkin et al.](https://arxiv.org/abs/2309.03194) model energy costs of transmission reliability. The transferable idea is to spend on precision when errors are consequential. These papers do not establish the best GPU policy or a biological implementation of H3.
- [Pollux, OSDI 2021](https://www.usenix.org/conference/osdi21/presentation/qiao) combines statistical and hardware efficiency. [Zeus, NSDI 2023](https://www.usenix.org/conference/nsdi23/presentation/you) studies energy and performance tradeoffs in training. This suggests reporting learning progress per joule and energy to common accuracy targets alongside complete runs.
- [Oyama et al., μ-cuDNN](https://arxiv.org/abs/1804.04806) study how kernel choice depends on shape and workspace. [Yang et al.](https://arxiv.org/abs/2312.02741) show why GPU power instrumentation needs validation. Their device-specific findings are not measurements of this RTX 5080. Repeat long windows in rotated order and check a cumulative energy counter where supported.

## What the equal-count diagnostic found

We reused the same 32 training batches, with four draws per sampling method, at initialization and at the end of four runs. Scoring, KP feedback and network weights were frozen within each comparison. Each reference direction concatenates the six convolutional weight gradients from all 32 examples. The two 13-row alternatives sample without replacement and use the inverse inclusion correction. The score-based version keeps H3's ranking and rescales its probabilities to sum to 13. It is a diagnostic with a fixed count, separate from H3's ordinary random count.

| Checkpoint | Uniform 13 | H3 scores with 13 | Ordinary H3 | Priced H3 |
|---|---:|---:|---:|---:|
| Initialization | 0.627 | 0.638 | 0.959 | 0.953 |
| Fixed KP with graph | 0.551 | 0.918 | 0.894 | 0.871 |
| H3 with graph | 0.587 | 0.922 | 0.887 | 0.865 |
| Priced H3 | 0.567 | 0.916 | 0.888 | 0.866 |
| Original H3 | 0.565 | 0.919 | 0.887 | 0.865 |

Values are mean cosine similarities to dense KP on the same batch. For H3 with graph, ordinary H3 sampled 10.97 rows on average at the final checkpoint and 28.76 at initialization. The adjusted price decreased its expected count from 10.69 to 9.67 for the same final inputs and state. It increased relative squared error from 0.258 to 0.317. This is the immediate cost of spending less on an identical state. The separate live training trajectories ended with higher aggregate participation under pricing.

The high final similarity for score-weighted selection is encouraging. A disjoint training-batch probe using the true loss gradient measured near-zero mean cosine for all these alternatives, including dense KP. This probe is noisy and does not establish improved future loss. The initial and final snapshots do not locate an epoch of transition or imply a monotone trajectory. Only 50-epoch training can measure the accuracy and energy of the proposed equal-count control under this protocol.

[Detailed frozen measurements](frozen.csv) · [Per-draw records](frozen_raw.csv) · [GPU packing results](packing_bench.json)

## Execution result

The classifier graph saved 10.55 seconds and 0.44 kJ for H3 relative to the fresh original, with an 8.81 MiB increase in peak memory. Fixed KP saved 9.52 seconds and 0.72 kJ from its graph. Neither difference is replicated across seeds in this study. A separate fused GPU packing kernel matched all checked gradients and weights exactly. In paired microbenchmarks with the same counts and frozen weights, packing averaged 1.535 versus 1.534 J per step initially and 1.040 versus 1.073 J at the final priced checkpoint. These short-window measurements do not prove full-run savings. The benchmark's peak allocations varied with measurement order, so use the isolated training jobs for memory comparisons.

## Mechanism to test next

1. **Separate selection from count.** Compare uniform 13, score-weighted 13, variable-count uniform replay and adaptive H3. Preserve the dense head, KP clocks, learning schedule and data order. The fixed 13 case is a diagnostic only. It controls for total participation. Verify what survives actual training and accounting for gather cost.
2. **Estimate the return on one additional update.** At identical saved early, middle and late training states, clone the KP and momentum states and try paired candidate subsets using shared randomness. Compare the next disjoint training batch's loss after the two trial updates. Measure the difference in whole-step joules separately using repeated windows. Include a zero-learning-rate check. Never update the training model from these offline probes.
3. **Make the game choose how much precision to buy.** If the benefit measurements predict real learning, define $G(p)$ as expected held-aside training loss reduction and $C(p)$ as measured step cost. At an interior optimum of $G/C$, marginal benefit per incremental joule equals average progress per joule. A participant should have higher probability when its marginal effect exceeds that price. Estimate these quantities from current KP credit and eligibility statistics only after testing their predictive power. No schedule, fixed count, extra forward path or external budget controller is implied. The exact marginal return is unknown.
4. **Falsify the claim.** Predefine a common validation stopping criterion and a 50-epoch comparison on fresh paired seeds. Report misses, energy to target, the test score at the selected checkpoint, wall time, peak memory and full-training energy. If adaptive counts cannot beat score-weighted fixed counts at equal learning quality, attribute the benefit to selection and retire the adaptive-count claim.

The current evidence is exploratory. A single reused development seed, post hoc validation targets and one GPU cannot establish a general energy advantage or a publication claim.

