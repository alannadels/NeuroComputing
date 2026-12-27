# Neuron Games with the controller folded into plasticity

## Recommendation

Keep the existing forward pass and signed Kolen–Pollack (KP) transport. Use the local plasticity rule to decide how much evidence a retained trace contributes. Let the same calculation value an extra trace for the next batch. Drop the separate reinforcement controller, extra teaching networks and periodic full feedback audits from this candidate. Keep a memory limit and a mechanism that enforces it.

The new candidate below is a derivation. Its local gain has been checked on frozen weights. It has **not** been trained. The three prior 50-epoch variants are separate experiments recorded in [the comparison](../../neuron-games/runs/vgg8b-kp-20261225-2003/comparison.md).

## What the three trained alternatives taught us

- **A, replacement.** Each of the seven hidden populations fits a learning-only linear classifier to normalized retained features and labels. It projects the signed output residual through that classifier. This removes all KP transport between affine blocks and keeps the inference model unchanged. It reached 78.98% test. The feedback direction carried important information.
- **B, adaptive alignment.** Separate the forward decay multiplier from the multiplier on the feedback discrepancy. With a relative mismatch cap of one, every layer intervened exactly once, at initialization. Its 91.89% versus 91.88% for initialization alone provides no evidence for ongoing control. Reading forward weights to enforce this cap limits the biological interpretation.
- **C, learned verification.** Every hidden population predicts a message from the signed output error, a local activation gate and a matrix learned on verified rows. The seven populations share a price for KP verification. The actual correction uses the inclusion probability, including when the sampled count is zero. A periodic full check estimates the squared residual after applying eligibility using a random-sign projection. The predictor scored 91.71% versus 91.44% for replay with zero predictions, and 92.22% for ordinary fixed KP. Its energy was 91.24 versus 83.27 and 81.44 kJ, respectively. Predicting credit gave a modest gain on the same sparse verification schedule in this seed. It did not pay for its overhead.
- **Scope of C.** The controller determined the fraction of already retained rows to verify. It could not recover traces discarded before the error arrived. At a requested 90% of retained feedback MACs plus calibration every 32 steps, actual verification took 90.31%. In hidden population order, observed verification percentages were 67.49, 100, 98.71, 99.91, 100, 100, 100. Saturation was an outcome of the shared price, not a manual boundary choice. The early one-boundary pilot is excluded.

## A local rule with a single memory

Use \(B\) for the number of examples forwarded and \(k_i\) for the number of traces retained by population \(i\). Define \(f_i=k_i/B\). For a CNN a population can be a block of channels whose traces share a common storage cost. In an SNN the temporal trace and its cost would be different. These SNN implications are untested.

Let \(g_i\) be the usual KP mean over retained examples. For a fixed per-example contribution, the full mean satisfies

\[
g_i^B=f_i g_i+(1-f_i)g_i^{\rm missing}.
\]

Ordinary prefix averaging behaves as if the unseen rows had exactly the retained mean. That estimator can be unbiased under uniform selection and still have high variance. Zero-filling the missing contribution instead gives \(f_i g_i\), which trades bias for variance. Training-mode BatchNorm and nested masking make the observed prefix contribution differ from a subset of fixed full-batch contributions, so the decomposition is a model for that case.

Let \(h_i\) denote the previous **normalized** momentum buffer. Predict only the missing part with history.

\[
\hat g_i=f_i g_i+(1-f_i)h_i,\qquad
h_i^+=h_i+(1-\beta) f_i (g_i-h_i).
\]

This is the first candidate. There is no second predictor or extra momentum buffer. If \(B=32,k=12,\beta=0.9\), new evidence has coefficient 0.0375 and history has coefficient 0.9625. Full participation recovers 0.1 and 0.9. The tradeoff is slower adaptation to real change.

With ordinary unnormalized SGD momentum \(v=h/(1-\beta)\), use

\[
v_i^+=[1-(1-\beta)f_i]v_i+ f_i g_i,\qquad
\Delta W_i=-\eta v_i^+.
\]

Average \(g_i\) over the retained count exactly once. Do not also divide that mean by \(B\). Mirror the actual displacement in KP and keep the original decoupled decay. Apply the factor to the local parameter update only. Multiplying the reverse teaching signal at every layer would compound the gains upstream.

**Strong null.** When the fraction is fixed this is algebraically a change to layerwise learning rate and momentum. The zero-filled update with ordinary momentum is a different and simpler baseline. Test both with identical symmetric-feedback and BP controls. There is no reason to claim that a change in momentum is a novel game.

## When should the rule trust today's evidence more?

Assume that individual contributions at a locally fixed state are independent with mean \(\mu_i\) and noise power \(V_i=\operatorname{tr}\operatorname{Cov}(g_{ij})\). Let \(A_i=\mathbb E\|\mu_i-h_i\|^2\) measure how stale the local history is. For a uniformly sampled subset of the same forward batch, the mean-square discrepancy between \(h_i+a_i(g_i-h_i)\) and the full KP mean is

\[
L_i(a_i,k_i)=(1-a_i)^2 A_i+V_i\left(\frac1B+\frac{a_i^2}{k_i}-\frac{2a_i}{B}\right).
\]

The shared examples in the sampled and full means account for the covariance term. Differentiating gives

\[
a_i^*=\frac{A_i+V_i/B}{A_i+V_i/k_i}
=f_i+(1-f_i)\frac{A_i}{A_i+V_i/k_i}.
\]

The normalized momentum update becomes \(h_i^+=h_i+(1-\beta)a_i^*(g_i-h_i)\). If both variances are zero the choice is immaterial. If \(k_i=0\), no new estimate exists and blindly coasting on stale momentum is risky. Keep a positive trace minimum.

- A stable direction with noisy samples calls for a gain near the retained fraction.
- A credible change in the useful direction calls for a gain closer to one.
- A fully observed batch recovers ordinary KP.
- This estimates a dense KP update. The dense KP update itself can be wrong for the task. Lower update MSE does not imply better training.

### Resource competition from the same objective

The reduction in risk relative to using only the prior is

\[
U_i(k)=\frac{k(A_i+V_i/B)^2}{A_i k+V_i}.
\]

For \(V_i>0\), the value of one more retained example is

\[
U_i(k+1)-U_i(k)=
\frac{(A_i+V_i/B)^2 V_i}{(A_i k+V_i)(A_i(k+1)+V_i)}.
\]

This supplies the local bid without a learned reward head. The proposal is a shared-capacity allocation problem with an additive potential. It does not establish nontrivial strategic behavior, truthful bidding or a Nash efficiency guarantee. The case for the game depends on showing that useful changes in marginal value predict *which* feasible reallocation helps at equal cost.

1. Before retention, use only past estimates. Jointly respect the MAC and saved-byte limits and nested counts. A row required by several layers must be priced as a complete feasible change, including any extra downstream messages.
2. Compute the normal forward on the whole batch. Retain the committed traces and transport one signed KP message along each retained path.
3. Use the local gain once on the parameter innovation. Mirror the realized SGD displacement. The classifier remains fully observed.
4. For a more adaptive variant, estimate \(V_i\) from a small random projection of per-example update contributions as in the earlier V3 probes. Estimate \(A_i\) from smoothed squared innovation less \(V_i/k_i\), truncated at zero. Update these estimates for the next batch only. Price all probes. A cheap first version uses only \(f_i\) and the existing fixed profile.

The allocation formula differs from V3's normalized variance bidding. It uses the same risk model to set update strength and marginal trace value. It still needs an external resource limit. If the bid cannot beat a fixed profile or if uncertainty estimates cost more than they save, omit the bidding step. Varying only the gain does not lower the MAC count of work already performed.

## Diagnostic evidence

1. **Counterfactual overlap.** At the frozen fixed-KP classifier, 48 disjoint pairs of 32 augmented training images and 16 groups of input features gave 5,760 group pairs. Overlap had 99.13% sign accuracy but 99.11% of actual interactions were negative. Balanced sign accuracy was only 50.98%. Adding a partner reversed whether a group helped in 16 of 11,520 directional comparisons. A joint-gain rule won over a norm-matched scalar on only 17 of 48 fresh batches. This is a classifier-only, evaluation-mode check of a hypothetical 0.05 SGD innovation. [Output](../../neuron-games/runs/vgg8b-kp-20261225-2003/diagnostics/head_interactions.json)
2. **Matching the output error.** A constrained reweighting step moved the retained signed output mean toward the full output mean. Across 32 training batches and four masks per batch the mean proxy error fell from 0.002205 to 0.001132. Relative squared convolution-update error barely changed, 1.389 to 1.379. Keeping the original direction and matching the reweighted norm reached 1.154. This control was diagnostic and would need the other calculation to know the target norm. [Output](../../neuron-games/runs/vgg8b-kp-20261225-2003/diagnostics/balance.json)
3. **Gain alone.** With 48 separate training batches of size 32 and four masks per batch, fit constant gains on 24 batches and evaluate on the other 24, then swap. Each layer is scored by total squared error divided by total squared dense-KP norm. The six convolutional layers have equal weight. The untrained and final network use the same examples and masks. Final feedback is reconstructed from the initialization and the exact real-arithmetic discrepancy identity, subject to FP32 drift. The final training weights were saved, the feedback tensors were not.
4. **Verification arithmetic.** On a frozen six-example training batch with 512 paired masks and adjusted probabilities to exercise every connection, learned predictions reduced squared error versus the zero predictor at every layer. The result supports the estimator under these conditions. It does not establish learning benefit across checkpoints. [Output](../../neuron-games/runs/vgg8b-kp-20261225-2003/diagnostics/kp_unbiased_check.json)

| Multiplier on the local KP gradient | [Initial](../../neuron-games/runs/vgg8b-kp-20261225-2003/diagnostics/shrinkage_initial.json) | [Final](../../neuron-games/runs/vgg8b-kp-20261225-2003/diagnostics/shrinkage.json) |
|---|---:|---:|
| 1 | 1.4402 | 1.3929 |
| \(\sqrt{k/B}\) | 0.7373 | 0.7047 |
| \(k/B\) | 0.6022 | 0.5806 |
| Fitted global | 0.6047 | 0.5824 |
| Fitted per layer | 0.6022 | 0.5810 |
| Fitted per channel | 0.6039 | 0.5819 |

These values test scaling toward zero, not a prior based on momentum. Scaling by a positive number leaves cosine unchanged. A study of matching full KP magnitude alone rewards shrinkage when most of a gradient is noise. In particular, the 58% reduction in squared error is **not** an accuracy gain. No result here establishes that a learned gain is justified.

## What would change the conclusion?

The first deciding measurement is whether yesterday's normalized momentum predicts today's missing contribution better than zero or the current retained mean on real changing-weight trajectories. Use a training-only diagnostic with occasional dense references at several training stages. If history fails that test, prefer the simpler \(k/B\) baseline. Compare matched global and layerwise optimizer controls under symmetric feedback. If only the optimizer change survives, describe it as such. Require improved energy and measured peak memory at a common validation target before making an efficiency claim.

Related ideas include [gradient filtering](https://arxiv.org/abs/1810.12273), [batch size and momentum scaling](https://arxiv.org/abs/1711.00489), [variance-controlled sampling](https://arxiv.org/abs/2402.17227), [synthetic gradients](https://proceedings.mlr.press/v70/jaderberg17a.html), [calibration estimators](https://www.tandfonline.com/doi/abs/10.1080/01621459.1992.10475217) and [local loss optimization](https://proceedings.mlr.press/v151/amid22a.html). The engineering question here is whether uncertainty in retained KP evidence can control both the update and the next retention decision cheaply enough to matter.

