# Neuron Games • H3 with shared credit

Branch **`ng/shared-credit-h3`** · derived from `ng/continuous-neuron-games` at [d1fa035](https://github.com/alannadels/NeuroComputing/commit/d1fa035e3382d0857859d9fe393d83dd47fa2721)

**The latest result is one exploratory ResNet-18 run.** It reached 94% trailing-three validation at 124.16 kJ, compared with 145.50 kJ for backpropagation (BP). It finished at 93.76% test accuracy. Training took longer and used more peak memory than BP. Both scored fixed-count KP controls used less energy over 50 epochs and missed that validation target. The experiment leaves open whether adaptive counts improve on a fixed-count rule given the **same** shared-credit computation.

**There is a unified CNN/SNN learning framework.** The models share an operator interface and a learning engine. They have different forward architectures and state. The [extracted rule](ng_continuous/shared_credit.py) takes a model, a trunk and a dense head. The caller supplies the topology. The original pilot trained a CIFAR ResNet. No SNN trial of that rule has been completed.

| Start here | Contents |
|---|---|
| [Unified operators](docs/shared_credit/UNIFIED_OPERATORS.md) | Model construction, shared execution, KP feedback, temporal state and the limits of the current implementation |
| [Dataset and architecture inventory](docs/shared_credit/DATASETS_AND_MODELS.md) | Model families, data sources, supported combinations, historical baselines and validation status |
| [Claim-by-claim references](docs/shared_credit/REFERENCES.md) · [reading index](docs/shared_credit/READING_INDEX.md) | The external result behind each ingredient, our derivations and alternatives discussed across eight research threads |
| [Evidence and provenance](docs/shared_credit/EVIDENCE.md) | Training results, target crossings, interpretation and identifiers of local research records |
| [Previous VGG8B handoff](NEURON_GAMES_VGG_HANDOFF.md) | Earlier adaptive H3, original controls, other architectures, historical environment and failed ablations. Its branch and next steps refer to the earlier snapshot. |

## Check the evidence first

Run from the repository root with Python 3.12. The first audit uses the standard library. The second uses CPU PyTorch and synthetic tensors. Neither starts training or requires datasets.

```shell
python -B scripts/check_h3_handoff.py
python -B scripts/check_shared_credit.py
```

The first checks the original VGG8B seed-7 evidence. The second verifies the extracted rule’s sampling, injection, projected correlations, KP transport and dense forward. The historical results below were audited separately on the source machine. They are summarized for context. The raw pilot archive stays local.

## What changed and why

Imagine a layer that subtracts the batch mean. If the incoming learning signal is $(3,0,0)$, the return is $(2,-1,-1)$. All three examples affected the mean, so all three receive credit. Running that calculation on only the selected example returns zero. Real training-mode normalization also subtracts a term involving the normalized activity. The [operator references](docs/shared_credit/REFERENCES.md) explain both terms.

This separates three questions. **Which images supply the initial message?** H3 scores them. **How many are sampled?** The score distribution sets the expected count. **Which images receive credit after interacting with the batch?** Potentially all of them. Compact H3 collapsed those last two decisions. The new rule keeps individual credit for the sampled images and uses one shared contribution for the others at each expensive convolution.

### 1. Dense numerical forward and supervised return

Every example passes through the original trunk and classifier. The dense classifier learns from $(\operatorname{softmax}(f_i)-y_i)/n$ for one-hot labels $y_i$. Let $h_i$ be the trunk output and $m_i$ the message returned by the classifier before any source sampling. The [full-row injection](ng_continuous/shared_credit.py) masks the message only after computing the logits and head update. Equality of the forward computation refers to identical parameters, inputs and state. Different updates yield different future weights.

### 2. Intrinsic participation with Direction A

For $n$ examples, [the score](ng_continuous/h2.py) and [cubic mean](ng_continuous/shared_credit.py) give

$$
r_i=\lVert h_i\rVert_F\lVert m_i\rVert_F,\qquad
\tau=\left(n^{-1}\sum_i r_i^3\right)^{1/3},\qquad
p_i=\min(1,r_i/\tau).
$$

When every score is zero set every $p_i=0$. The score equals the Frobenius norm of a vector outer product. Its relationship to a convolutional update or later loss is empirical. The exponent 3 is a design choice. There is no controller, count budget, imposed floor or epoch transition. Equal positive scores admit the whole batch.

[Direction A](ng_continuous/shared_credit.py) sorts by score in ascending order. In that order let $C_j=\sum_{i\le j}p_i$ with $C_0=0$. Draw one $u\sim U[0,1)$ and take

$$
z_j=\lceil C_j-u\rceil-\lceil C_{j-1}-u\rceil,\qquad
K=\sum_j z_j,\qquad \mathbb{E}[K\mid h,m]=\sum_j p_j .
$$

Restore input order. The shifted unit lattice hits an interval of length $p_i\le1$ with probability $p_i$. The total is either the floor or ceiling of the sum. The draws are dependent. Direction A changes their joint behavior, leaving expected participation unchanged for the same scores. Inject $m_i/p_i$ for selected rows and zero otherwise, once. Expectation recovers the boundary message wherever $p_i>0$. This does not prove unbiased learning through a mask-dependent projection.

### 3. Shared credit for each convolution

Let $S$ be the selected indices, $O$ the complement and $m=|O|$. Build $A$ with one basis row per member of $S$ and, when $m>0$, one row $\mathbf{1}_O^\top/\sqrt m$. The same mask is reused across the trunk. For the current incoming drive $D$ and saved activations $X$, $P=A^\top A$ keeps selected rows intact and replaces the others by their mean **at each channel and spatial coordinate**. The normalization makes the extra row a unit vector, so projecting twice changes nothing.

Writing the convolutional weight correlation with implicit patch and position summation gives

$$
\widehat G=(AD)^\top(AX)=D^\top P X,\qquad
\widehat M=A^\top T_B(AD)=T_B(PD).
$$

Here $T_B$ is the row-wise linear KP input return when the operator has a feedback path. The identities hold because extracting patches and applying the common linear feedback map commute with mixing batch rows. Expand the return before the next normalization, gate or branch operation. Keep the full forward state. [The implementation](ng_continuous/shared_credit.py) packs both operands for weight learning and expands the feedback return. It does not edit forward BatchNorm or special-case the last layer.

The omitted mean minimizes $\sum_{i\in O}\lVert D_i-c\rVert_F^2$ over a common $c$. For a fixed incoming drive, the exact local correlation lost is

$$
G-\widehat G=\sum_{i\in O}(D_i-\bar D_O)^\top(X_i-\bar X_O).
$$

With no omitted rows the calculation is dense. With one omission it is also exact locally. With more, the centered interaction can matter. Earlier projections can already have changed $D$. The [residual correction study](docs/shared_credit/EVIDENCE.md#record-1) examined additional randomized estimators offline. The trained variant uses **only** the deterministic projection conditional on the draw. The extra row represents a group and does not force another example to participate.

### 4. KP and universal operators

The [operators](ng_v1_frozen/operators.py) implement different local eligibility, return and update calculations for convolutions, normalization, gates, pooling, additions and temporal dynamics. For a mirrored pair in stored orientation, the [shared KP engine](ng_v1_frozen/engine.py) applies the same momentum-SGD displacement $\Delta_t$ and decay $d$.

$$
W_{t+1}=(1-d)W_t+\Delta_t,\qquad
B_{t+1}=(1-d)B_t+\Delta_t,\qquad
B_{t+1}-W_{t+1}=(1-d)(B_t-W_t).
$$

This contracts discrepancy per optimizer step. Changing batch size changes the alignment clock per epoch. Symmetric feedback uses the current forward weight directly. The present experiment is supervised. Earlier game, pricing, Shapley, reinforcement-learning and Hebbian ideas are research context, with no learned allocation policy in this rule.

## Evidence and competing explanations

[Recorded comparison](docs/shared_credit/EVIDENCE.md#record-2) · [target crossings](docs/shared_credit/EVIDENCE.md#record-3) · [pairing audit](docs/shared_credit/EVIDENCE.md#record-4)

ResNet-18, CIFAR-10, seed 301, batch 32, 50 epochs. Only the shared-credit arm was newly trained in this comparison. All six controls are archived runs with matching initialization, splits, data order, augmentation states and learning rates. Fixed controls use the H3 score with fixed total inclusion mass. The second randomizes the order. Neither uses the new projection.

| Method | Test | Final 3-epoch validation | First 94% rolling validation | Total kJ | Train s | PMAC | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Shared H3, cubic** | **93.76%** | **94.07%** | **50 · 124.16 kJ** | **124.16** | **534.8** | **2.0541** | **522.43** |
| Compact H3, cubic | 89.26% | 89.55% | Miss | 126.50 | 510.8 | 2.4575 | 522.45 |
| Ordered scored fixed KP | 93.24% | 93.40% | Miss | 122.44 | 494.6 | 2.2635 | 493.02 |
| Random-order scored fixed KP | 92.89% | 93.26% | Miss | 120.95 | 486.9 | 2.2635 | 490.91 |
| BP | 93.49% | 94.20% | 50 · 145.50 kJ | 145.50 | 479.2 | 3.7451 | 457.96 |
| Dense KP | 94.20% | 94.23% | 49 · 151.53 kJ | 154.63 | 534.1 | 3.7451 | 516.98 |
| Full-row H3, arithmetic | 94.02% | 94.51% | 49 · 152.12 kJ | 155.23 | 554.4 | 3.7452 | 518.42 |

- Shared H3 gained 0.27 test percentage points over BP on this seed. It used 14.66% less training energy and 45.15% fewer estimated MACs, took 11.61% longer and used 14.08% more peak allocated memory. A single exploratory seed cannot establish superiority or equivalence.
- Against ordered fixed KP it gained 0.52 points at 1.41% higher energy. The shared arm selected 27.39% of initial messages and processed 30.52% of dense convolutional learning rows after packing. The compact arm selected 48.40%. Identical selection laws can produce different masks as model trajectories diverge.
- The predeclared shared-pilot target was 94% **rolling validation**, reached with 14,110 correct predictions across three evaluations of the same 5,000 validation items. Epoch 50 alone was 94.32%. The final test remained below 94%. The original transfer study used 90% as its primary target. Earlier controls are reanalyzed here.
- A 20% reduction relative to BP at this target would require at most 116.40 kJ. [Matched-energy measurements](docs/shared_credit/EVIDENCE.md#record-5) show 91.99% rolling validation at the last affordable shared epoch, 46. Misses have no observed energy to target. Never substitute their final kJ as a successful crossing.

### How the experiments narrowed the question

| Stage | Result and remaining uncertainty |
|---|---|
| [VGG8B seed 7](NEURON_GAMES_VGG_HANDOFF.md) | Scored fixed KP reached 93.36% at 81.47 kJ, versus 91.85% at 80.54 kJ for uniform fixed KP and 92.88% at 82.88 kJ for independent adaptive H3. Scoring helped at the same count here. The 13/32 count came from earlier VGG participation and is an ablation only. |
| [Agreement](docs/shared_credit/EVIDENCE.md#record-6), [ordered sampling](docs/shared_credit/EVIDENCE.md#record-7) and [competitive plasticity](docs/shared_credit/EVIDENCE.md#record-8) | Agreement predicted how closely sampled convolutional updates approximated dense KP. Evidence that it could predict the benefit of buying more rows was weak. Reduced scalar error variation or high cosine alone failed to establish lower subsequent loss. |
| [VGG8B seed 101](docs/shared_credit/EVIDENCE.md#record-9) | Ordered H3 reached 93.06% at 81.03 kJ versus BP at 93.55% and 108.87 kJ. Scored fixed KP reached 93.38% at 81.43 kJ. The competitive arm collapsed to 10.00% test. The apparent VGG energy benefit did not resolve adaptive versus fixed counts. |
| [Transfer screen](docs/shared_credit/EVIDENCE.md#record-10) and [ResNet seeds 301–303](docs/shared_credit/EVIDENCE.md#record-11) | The short screen varied model and dataset. In the longer ResNet comparison, compact Direction A lost to ordered fixed KP on all three test accuracies. [The batch-128 study](docs/shared_credit/EVIDENCE.md#record-12) stopped early as a study. One 200-epoch arm completed. It cannot establish a paired result. |
| [Clipping](docs/shared_credit/EVIDENCE.md#record-13) and [power means](docs/shared_credit/EVIDENCE.md#record-14) | Seed 301 clipping and arithmetic admission each reached 92.23% test. Dense KP reached 94.20%. Neither clipping nor changing the exponent alone closed the gap. |
| [Full row](docs/shared_credit/EVIDENCE.md#record-15), [selected plasticity](docs/shared_credit/EVIDENCE.md#record-16) and [spatial mean](docs/shared_credit/EVIDENCE.md#record-17) | Full-row arithmetic H3 recovered 94.02% test at high cost. Restricting weight learning to selected images fell to 76.84%. A spatial-mean residual recovered 93.10%. These differ from sharing across omitted images at each spatial site. |
| [Layer probes](docs/shared_credit/EVIDENCE.md#record-18), [signed benefit](docs/shared_credit/EVIDENCE.md#record-19), [bias decomposition](docs/shared_credit/EVIDENCE.md#record-20) and [costs](docs/shared_credit/EVIDENCE.md#record-21) | H3 beat random subsets on average cosine in all 112 probed checkpoint–convolution pairs. Signed usefulness was weak. The squared bias fraction of last-convolution compact error under cubic sampling was 57.5%, 74.4% and 77.2% at the three compact ResNet endpoints, versus 1.7% and 1.4% at the two VGG endpoints. This motivates preserving interactions. It does not isolate the last layer, residuals, pooling or shapes as a single cause. |

## Reproduction boundaries

The [recorded pilot protocol](docs/shared_credit/EVIDENCE.md#record-22) specifies FP32 eager execution, TF32 disabled, SGD with momentum 0.9, cosine learning rate starting at 0.1 and multiplicative decay 0.0001 per step. There are 45,000 training, 5,000 validation and 10,000 test items. Each epoch has 1,406 batches of 32 and one of 8. The [archived training loop](docs/shared_credit/EVIDENCE.md#record-23) integrates [NVML board power](recurrent-lif/energy.py) over training only. Evaluation, checkpoint I/O and host power are outside the reported kJ. Peak MiB is allocated training memory. PMAC is an analytical count in units of $10^{15}$ multiply-accumulates including projection work.

The branch adds the [architecture-independent rule](ng_continuous/shared_credit.py), [operator test](scripts/check_shared_credit.py) and handoff material. Existing adapters and the frozen engine are unchanged. Refer to the [operator guide](docs/shared_credit/UNIFIED_OPERATORS.md) for use with a new model. Training drivers, per-run settings, data, weights and diagnostic dumps stay outside this extraction. [Evidence records](docs/shared_credit/EVIDENCE.md) identify the original files by repository-relative path and digest.

## Next experiment to propose

1. Freeze cubic ordered H3, the projection and the measurement scope. Pair the same initialization, split, transforms, order, learning-rate sequence and optimizer clocks. Repeat seeds 302 and 303 for continuity. Treat all three as exploratory given earlier diagnostic use. Reserve fresh seeds and predefine precision or power for confirmatory claims.
2. Cross adaptive versus ordered scored fixed admission with compact versus shared credit. Include random-order scored fixed and uniform fixed controls, dense KP and full-row **cubic** H3. The existing arithmetic full-row run changes two factors. For fixed ablations alone use 13/32 and 3/8. Report actual source counts, packed rows and target misses.
3. Include matched symmetric feedback and BP. Give BP equivalent augmentation, optimizer, clipping, schedule, precision, batch, tuning and implementation opportunities. Randomize run order within seed, isolate the GPU and report repeated energy measurements. Compare paired accuracy differences, target attainment and energy, time, MACs and memory with uncertainty. Set any noninferiority margin before collecting confirmatory results.
4. Transfer the frozen law first to VGG8B, then CIFAR-100 and MobileNetV2. Choose targets and horizons per architecture–dataset recipe using matched BP and published protocols. Keep the validation set for decisions and reserve the test set. For an SNN, first specify the source unit, recurrence, masks over time, state expansion and cost accounting. Verify dense-limit and temporal equivalence before an energy study.

## Prompt for the next research session

> Start on ng/shared-credit-h3. Read NEURON_GAMES_HANDOFF.md and the two linked model maps. Run both read-only audit scripts. Explain the distinction between a source image and a receiving row. Preserve the dense numerical forward pass and classifier, KP feedback, universal operators and intrinsic participation. No separate controller, fixed production count, minimum or epoch switch. Use the claim references and archived evidence to propose the paired shared-versus-compact and adaptive-versus-fixed experiment, including fair BP and symmetric controls. Explain the plan and limitations before training.
