# NG-V1 follow-up — allocate participation by the update it preserves

Design proposal only. NG-V1 is frozen. No new training has been performed.

## What the saved runs tell us

At batch 32 on seed 7, V1 and fixed KP both spent 3.9142 PMAC. The fixed arm used the whole-run V1 column totals, including future allocations. It tested when to spend a budget, not whether V1 discovered a useful budget. Both hit the 91.5% rolling validation target only at epoch 50. V1 led at rolling validation (91.69 vs 91.51), trailed on test by four images out of 10,000 (91.81 vs 91.85), and cost 2.66 kJ and 72.24 MiB more. V1 recorded its peak memory in epoch one.

For each full step, let work be the dot product of layer counts and learning MACs per row. A two-group fit with separate means for epochs 1–15 and 16–50 explains 90.70% of work variance on seed 7 and 90.66% on seed 4. This is descriptive. The epoch boundary is prescribed and the means are fitted after training. It does not show that the controller had no effect on accuracy. A two-phase control with identical per-phase layer totals is necessary.

On VGG8B the costs from the current universal operators are

| Allocation group | Learning MMAC per row | Saved eligibility KiB per row |
|---|---:|---:|
| Conv 1 | 305.529 | 652 |
| Conv 2 | 452.985 | 2304 |
| Conv 3 | 452.985 | 576 |
| Conv 4 | 452.985 | 1152 |
| Conv 5 | 188.744 | 352 |
| Conv 6 | 39.846 | 88 |
| Both linear layers | 2.118 | 17 |

A group pays its own weight update and transport from the next group where applicable. These are not wall-clock prices. V1 limits the head to 50–75% of B and uses it to set an upper bound for every convolution. This couples the cheapest decision to all the expensive decisions.

## Direct diagnostic

Use the two accompanying CPU scripts from the NeuroComputing root with the neuron-games Python environment and the root on PYTHONPATH. Neither calls optimizer.step. The head probe takes eight random seed-7 training batches and holds each batch fixed across masks. It compares layerwise local weight update directions to KP with all 32 rows at the same weights. Final feedback is reconstructed in real-arithmetic approximation from the mirrored SGD identity B_t−W_t=(1−d)^t(B_0−W_0), since the saved classifier checkpoint omits feedback. Float32 roundoff and GPU/CPU differences are possible. All ordinary forward logits matched within torch.testing.assert_close tolerance.

| Mask at final weights | Conv 6 cosine | FC 1 cosine | FC 2 cosine | Estimated 50-epoch direct PMAC |
|---|---:|---:|---:|---:|
| Recorded V1 | 0.396 | 0.565 | 0.647 | 3.91422 |
| All rows at classifier | 0.410 | 1.000 | 1.000 | 3.91638 |
| All rows at conv 6 and classifier | 1.000 | 1.000 | 1.000 | 3.96614 |

The extra saved tensors for the classifier-only change are at most 0.25 MiB per step in this trace. Neither GPU peak nor energy is predicted by that number. The cosine of one is expected by construction for fully participating upper layers. The useful result is how little nominal extra work is needed. This does not measure validation progress. No classifier-specific assumption is needed in a general controller.

## Proposed game

Keep the full forward, shared eligibility memory, KP credit and SGD exactly as in V1. Before a step choose nested integer counts 1 ≤ k1 ≤ … ≤ kL ≤ B using previous observations. Each population estimates what an additional eligible row contributes to preserving the full-participation KP weight update.

For a synaptic block l define u_li as example i's local weight-update contribution, the contraction of the presynaptic eligibility with the local KP drive, undoing mean-loss scaling. For fixed vectors and uniform sampling without replacement, the expected squared error of the sample mean relative to the full mean is

    D_l(k) = tr(S_l) (1/k − 1/B)

where S_l is finite-population covariance with divisor B−1. This follows from the variance of inclusion indicators under a simple random sample. Actual NG uses prefix BatchNorm reductions and truncated feedback, so u_li can depend on other counts. This formula is a proxy inside NG. Check it against occasional offline full-KP references before relying on it.

Estimate the variance via small random projections of the already retained local contributions, sampled periodically. For convolution, sample a few shared weight coordinates and sum presynaptic input times drive over spatial sites for each example. Never materialize per-example dense gradients. Pool multiple windows, scale for the coordinate sampling rate, and account for probe time, memory and MACs. Use a common normalization for scale, e.g. divide by a slow estimate of squared full update norm plus a stabilizer. At counts below two, reuse the prior estimate and periodically obtain a larger probe. Stop estimating if the probes cost more than they save.

A row's marginal reduction in the proxy is A_l/[k_l(k_l+1)] with A_l the estimated normalized variance. Charge c_l direct learning MACs and m_l retained bytes per row. Pay for the entire set of layers that must move together to preserve nesting. Use the actual short batch size. With linear prices the independent continuous optimum is sqrt(A_l/(λ_C c_l+λ_M m_l)), clipped to [1,B]. For violated order pool adjacent groups and replace numerator and denominator by the group sums. Round with explicit feasibility checks. Use a hard peak allowance every step, including step one, and track a cumulative compute budget. If a budget is supplied, derive prices from the constraint rather than a fixed cap on prices. The budget is an externally disclosed tradeoff. It is not inferred from CIFAR labels or epoch numbers.

The controller should earn its overhead. Maintain a simple fixed feasible reference. Switch only when the projected gain of the proposed allocation over that reference exceeds measurement uncertainty and the overhead charged in the same units. This is a conservative heuristic, not an accuracy guarantee. The cheap classifier can already be tested as a static control before implementing the game.

## Short falsification sequence

1. Freeze a common convolution schedule independent of the new test seed. Compare the original head count and full head. Add the same option to the matched symmetric and masked BP controls. Keep ordinary BP as the fully dense baseline.
2. Compare a two-phase replay, a fixed full-head reference and adaptive allocation, holding total MAC allowance and peak saved-byte allowance constant. Include controller overhead. Exact offline replays using same-seed totals must be labelled retrospective. Allow an equally tuned static allocation on a separate development seed.
3. Cross fixed vs adaptive with KP vs symmetric feedback, using identical prefix operators. Report the adaptive advantage under each feedback choice and their difference. A difference near zero supports a general allocator rather than KP-specific synergy. Compare actual hit rates and costs, accuracy at equal budgets, and final test accuracy on untouched seeds. Do not select the design using seed 7 test scores.
4. If the static control matches the adaptive rule at lower energy or peak memory, keep the static design. Dense masked autograd BP failure is a stability observation about that estimator, not evidence that KP is necessary.

