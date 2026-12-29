# Neuron Games • adaptive H3 handoff

Branch `ng/continuous-neuron-games` · VGG8B · CIFAR-10 · batch 32 · 50 epochs

**Current question.** Does letting participation vary with the learning signal save GPU energy at comparable accuracy? The strongest diagnostic so far is a scored, fixed-count control. It selected 13 examples per full batch and beat adaptive H3 on both test accuracy and energy on seed 7. **13 belongs only to the ablations.** The priority is to find out whether adaptive participation adds value beyond selecting informative examples.

## Prompt for the next chat

> Continue Neuron Games on branch ng/continuous-neuron-games. Read NEURON_GAMES_HANDOFF.md and run python -B scripts/check_h3_handoff.py first. Explain how adaptive H3, Kolen–Pollack feedback and the universal operators work together. Keep the forward pass and classifier dense. Participation must emerge from the learning rule without a separate controller, fixed budget or epoch switch. The 13-example arms are ablations only.
>
> Use the recorded numbers to explain what we know about which examples to select versus how many. Propose the smallest paired, multi-seed VGG8B experiment on CIFAR-10 that can isolate the value of adaptive participation against scored fixed-count KP, uniform fixed KP, matched symmetric feedback and fair BP controls. Prioritize measured GPU energy at comparable accuracy and energy to a common validation target. Include time, peak memory and MACs. Identify what needs to change for CIFAR-100 and other CNNs. Challenge weak claims and show me the plan before launching training.

## What the game does

The full batch goes through the usual numerical forward pass. Every example contributes to the classifier update. H3 uses credit coming back from that classifier to decide which examples participate in learning across all six convolutions. It makes one decision per example for the whole trunk. The selection happens after the logits have been computed.

1. For example $i$, take its final convolutional features $x_i$ and the returning Kolen–Pollack (KP) message $m_i$. Compute $r_i=\lVert x_i\rVert_2\lVert m_i\rVert_2$. This is the magnitude of a potential local outer-product update. It is a proxy for learning value. A large norm alone says nothing about whether that update improves generalization.
2. For a batch of $n$ examples use the cubic mean $\tau=(\frac{1}{n}\sum_i r_i^3)^{1/3}$ and $p_i=\min(1,r_i/\tau)$. If every score is zero, use zero probabilities. The power $q=3$ was an exploratory choice. It controls how sharply large scores affect the threshold.
3. Draw independent $z_i\sim\mathrm{Bernoulli}(p_i)$. The actual count $K_t=\sum_i z_i$ has conditional mean $\sum_i p_i$. Equal positive scores admit everyone. Concentrated scores can admit far fewer. There is no required minimum, separate budget, controller, epoch switch or prescribed decline over training.
4. For selected rows apply $m_i/p_i$ once at the classifier–trunk boundary. Other rows contribute zero at that boundary. The conditional expectation recovers each original boundary message for positive $p_i$. BatchNorm couples examples deeper in the trunk, so this identity alone cannot establish unbiased dense gradients for the network.

See [score](ng_continuous/h2.py), [power mean](ng_continuous/h3_power.py), [compact learning path](ng_continuous/h3_compact.py) and [CUDA graph execution](ng_continuous/h3_efficiency.py). Previous controllers, memory policies and pricing experiments remain available as research history. Adaptive H3 needs no separate memory controller.

### What KP and the universal operators do

| Component | Role in a learning step |
|---|---|
| Universal operators | Each operation defines its forward computation, the local state or eligibility it saves, how it transforms incoming credit and any local parameter update. In a schematic update $G_\ell=\sum_i E_{i,\ell}^{\top}M_{i,\ell}$, the operator supplies the layer-specific computation. Convolutions accumulate spatial correlations. Gates, normalization, pooling, reshaping and residual paths each have their own credit rules. LIF uses temporal state and surrogate gates. |
| KP | Supplies the feedback weights used in credit transport. In the stored orientation a mirrored pair gets the same momentum-SGD displacement $D_t$ and decay $d$, so $W'=(1-d)W+D_t$ and $B'=(1-d)B+D_t$. Their discrepancy contracts by $1-d$ per optimizer step. With $d=10^{-4}$, changing batch size changes alignment per epoch. Whether this explains an accuracy gap remains open. |
| Symmetric control | Uses the current forward weights directly for feedback. In “fixed symmetric”, **fixed** refers to the participation count. The feedback follows training. |
| H3 | Uses returned credit and local features to choose the examples whose convolutional updates are computed. The operators still specify how to compute those updates. |

The [operators](ng_v1_frozen/operators.py), [model adapters](ng_v1_frozen/models.py) and [KP update](ng_continuous/kp_clocks.py) separate these responsibilities. Preserve the frozen snapshot and its hashes. Implement proposed changes in new modules so the historical experiments stay auditable.

## What the controls test

| Arm | Selection and purpose |
|---|---|
| `fast` / adaptive H3 KP | Cubic-mean probabilities, independent draws, variable count. This is the candidate learning rule. |
| `fixed_fast` / uniform fixed KP | Take the first 13 rows of a shuffled batch of 32, or 3 of the final 8, with $n/K$ scaling. The count was chosen near the exploratory participation average of about 40%. This tests how much plain subsampling buys. |
| `scored_fixed` / H3 scores with fixed count | Keep H3 scores and choose $\alpha$ so $\sum_i \min(1,\alpha r_i)=K$. Randomize order and draw exactly $K$ distinct examples by systematic sampling. Apply inverse inclusion weighting once. This asks how much scoring buys at the same count. |
| `random_kp` in the earlier suite | Replay each adaptive step's count and select a uniform subset. This controls for the realized count schedule. |
| Dense KP, symmetric variants, BP-32 and BP-16 | Separate feedback, participation, and cost of ordinary smaller batches. BP-16 rebatches all images and takes more optimizer steps per epoch. |

[Fixed and replay controls](ng_continuous/h3_ablation_game.py) · [Scored fixed implementation](ng_continuous/h3_scored_fixed.py) · [Sampler checks](ng_continuous/h3_scored_fixed_test.py)

**Interpretation limit.** Scored fixed versus adaptive changes count variability, probability normalization and dependence between draws together. The comparison cannot identify count timing alone. A shuffled prefix can release unused state early. Scoring needs activations until credit arrives. The adaptive GPU path also waits for a count before dispatching the selected convolutional work. These are concrete costs to profile.

## Evidence to carry forward

### Latest matched comparison • exploratory seed 7

VGG8B, CIFAR-10, 45,000 training / 5,000 validation / 10,000 test images, 50 epochs and 70,350 optimizer steps. Same initialization, order, learning rates, dense classifier graph, KP and universal operators. The earlier graph controls were reused. Both fixed arms selected 914,050 examples for the convolutional updates.

| Method | Final test | GPU kJ | PMAC | Peak MiB | Train s | Conv participation | First 92% validation, epoch / kJ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform fixed KP | 91.85% | **80.54** | 3.8740 | **398.65** | **305.10** | 40.62% | 50 / 80.54 |
| Scored fixed KP | **93.36%** | 81.47 | 3.8740 | 446.75 | 314.38 | 40.62% | **47 / 76.59** |
| Adaptive H3 KP | 92.88% | 82.88 | 3.8820 | 498.40 | 324.79 | 40.81% | 47 / 78.39 |

At equal counts, scoring gained **1.51 test percentage points** for an additional 0.93 kJ over uniform. Relative to scored fixed, adaptive H3 lost 0.48 points and used 1.41 kJ, 51.65 MiB and 10.41 seconds more. Adaptive H3 beat uniform on energy to 92% validation while spending more over 50 epochs. This seed has been used for exploration. It cannot establish statistical significance.

The target uses the first crossing of a trailing three-epoch validation mean. Only epoch 50 has a test score. GPU energy integrates training-only RTX 5080 board power, excluding setup and evaluation. Peak memory is PyTorch allocated memory. PMAC measures model products plus specified scoring work. Sampling, sorting, indexing and synchronization enter wall time and energy. Lower average power can still cost more energy if training runs longer.

[Main comparison](neuron-games/runs/vgg8b-h3-scored-fixed-20261227-0108/report.md) · [Validation crossings](neuron-games/runs/vgg8b-h3-scored-fixed-20261227-0108/targets.csv) · [Training stages](neuron-games/runs/vgg8b-h3-scored-fixed-20261227-0108/stages.csv) · [Independent sampler check](neuron-games/runs/vgg8b-h3-scored-fixed-20261227-0108/verified.json)

### Earlier evidence • separate execution paths

The [earlier 24-run ablation](neuron-games/runs/vgg8b-h3-ablation-20261226-1610/report.md) averaged seeds 7, 8 and 9. The scored fixed arm was absent. Keep these means separate from the single-seed graph comparison above.

| Method | Test | GPU kJ | PMAC | Peak MiB | Train s |
|---|---:|---:|---:|---:|---:|
| BP-32 | 93.66% | 111.01 | 6.4002 | 493.27 | 411.53 |
| BP-16 | 93.39% | 134.56 | 6.4002 | 389.79 | 538.03 |
| Dense KP | 93.57% | 108.52 | 6.4002 | 487.90 | 400.03 |
| Fixed symmetric | 92.25% | 77.77 | 3.8740 | 353.24 | 295.11 |
| Uniform fixed KP | 92.09% | 81.02 | 3.8740 | 389.53 | 312.89 |
| Random KP at H3 counts | 91.70% | 81.57 | 3.8704 | 488.48 | 317.74 |
| H3 symmetric | 91.67% | 82.32 | 4.0526 | 453.30 | 323.56 |
| Adaptive H3 KP | 92.88% | 82.32 | 3.8704 | 489.18 | 331.11 |

The earlier adaptive H3 mean saved 28.69 kJ at a cost of 0.78 test points versus BP-32. Fixed symmetric led this comparison on energy, peak memory and time. That is a serious baseline. The [GPU price pilot](neuron-games/runs/vgg8b-h3-efficiency-20261227-0018/report.md) reached 91.87% at 83.77 kJ with 42.69% participation on seed 7. Its added pricing did not improve the adaptive graph result.

[Paired statistics](neuron-games/runs/vgg8b-joint-20261226-2037/statistics.md) · [Mechanism research and diagnostics](neuron-games/runs/vgg8b-h3-efficiency-20261227-0018/research.md) · [Power-mean sensitivity](neuron-games/runs/vgg8b-h3-power-20261226-1458/report.md)

## Recommended next work

1. Freeze the adaptive $q=3$ path and the strong controls. Before training, specify fresh paired seeds, the primary validation target, how to handle missed targets, and the accuracy trade-off to report. No numerical non-inferiority margin has been agreed. Report paired differences and uncertainty, including failures. Keep the previously examined seeds visibly separate.
2. Replicate the three graph arms on CIFAR-10 and pair them with matched symmetric feedback and BP. Give BP comparable optimizer tuning, execution optimizations, batch-size options and selection access where applicable. Label masked BP separately from dense BP. Share initialization, data order, augmentations, learning-rate schedule and evaluation. Rotate run order to limit thermal drift.
3. Separate *which examples* from *how many*. Use matched counts for score versus uniform comparisons. To test count timing, compare an adaptive schedule with a shuffled replay of its counts, keeping the scoring, sampler, correction and total work matched. Keep short tails separate. Label replay as an offline diagnostic. Profile activation lifetimes and count synchronization before redesigning the rule.
4. Evaluate fixed-duration energy and energy to common quality alongside test accuracy, time, peak allocated memory, PMAC and per-epoch participation. Compare accuracy at matched energy using validation traces. Avoid claims of an adaptive win if scored fixed or tied feedback gets the same quality more cheaply.
5. Move to CIFAR-100 after checking the mechanism. The [data package](neuron-games/cifar/neuron_games/data.py) supports it, but the [trainer](ng_continuous/h3_ablation_train.py) assumes CIFAR-10, ten outputs and specific cost and pairing checks. Generalize and verify those first. Other CNNs require architecture adapters, saved-state handling, per-layer checks against dense references and revised MAC accounting. The optimized path currently expects VGG8B features of shape `[N,512,2,2]` and batches of 32 or 8. For SNNs, reuse the operator interface with temporal eligibility and spike-specific credit. Transformer support is future work.

## Verify a new checkout

From the repository root, this audit uses only the Python standard library. It checks recorded results without launching training, using CUDA, or loading a dataset.

```powershell
python -B scripts/check_h3_handoff.py
```

It verifies the frozen manifest and source digests, paired initial state and epoch order, fixed schedules, reported scores and validation crossings for the three graph arms. It checks the saved GPU verification record. Independent evaluation from weights requires the original local checkpoints.

For source-level checks, use an environment with the research dependencies. The recorded environment used Python 3.12, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, NumPy 2.5.4 and nvidia-ml-py 13.615.71. Use the CIFAR package below for these modules. A different `neuron_games` package also lives under `neuron-games/src`.

```powershell
$env:PYTHONPATH = (Resolve-Path 'neuron-games/cifar').Path
python -B -c "from ng_continuous.v1_ablations import verify; from ng_continuous.h3_efficiency_probe import test_sampler; verify(); test_sampler()"
```

- [Frozen imports](ng_v1_frozen/references.py) check a sibling `../NeuroComputing-cifar-clean` first. The matching [CIFAR package](neuron-games/cifar) is included here for standalone checkouts. The training data path still defaults to `../NeuroComputing-cifar-clean/data/raw` with CIFAR-10 extracted. Model weights, datasets, machine logs and virtual environments stay local. [Portable run metadata](reports/portable_run_metadata.json) preserves 25 older configuration records keyed by original filename, with local roots mapped to repository-relative paths.
- [Graph runner](ng_continuous/h3_efficiency_trial.py), [scored fixed runner](ng_continuous/h3_scored_fixed_train.py) and [scored report](ng_continuous/h3_scored_fixed_report.py) use historical control locations. Seed 7 uses [the V1 BP reference](neuron-games/runs/vgg8b-v1-ablations-20261225-132003/b32_s7_bp). For fresh seeds, produce paired BP histories and parameterize the reference and report paths first. The scored runner expects `verified.json` from the CUDA sampler test in its output root. Always write new runs to new folders.
- Preserve the historical file bytes. Git attributes protect frozen and hashed files against line-ending conversion. The standalone audit compares the archived experiments to their original source. No new training is part of this handoff.
