# Biology mechanisms that could cut training energy for our Kolen-Pollack rule

Date: 2026-11-27. Scope: mechanisms from neuroscience that change only the learning rule (which samples learn, how big each update is, when a layer stops learning, how weights are consolidated). The forward pass stays PyTorch's own conv-BN-ReLU VGG8B. Target: fewer steps to a target accuracy, or less compute per step, in an 8-epoch CIFAR-10 run (and the CIFAR-100 early-epoch lag).

Conventions:
- **Reported** = a number taken from the cited paper.
- **Inference** = my own reasoning or arithmetic, not measured by anyone.
- "Applies to backprop" says whether the same change can be made to the autograd baseline, so the comparison stays fair.
- Companion note: `reports/Faster Kolen Pollack training energy.md` already covers the KP-specific alignment levers (B0 initialisation, warmup, decay, weight mirrors, cheaper kernels). I do not repeat that research here. Section 11 only summarises it.
- Neuroscience citations are given with DOI links from their bibliographic records. ML numbers below were checked against the paper text or abstract this session unless marked otherwise.

---

## 0. Two facts that decide which mechanisms can work

### 0.1 Where the backward compute is (inference, my arithmetic)

VGG8B = conv128-conv256-pool-conv256-conv512-pool-conv512-pool-conv512-pool-fc1024-fc ([Nøkland & Eidnes 2019](https://arxiv.org/abs/1901.06656)). Forward multiply-accumulates (MACs) per 32x32 image:

| Layer | Output map | MACs (forward) | Share |
|---|---|---|---|
| conv1 3->128 | 32x32 | 3.5 M | 0.4% |
| conv2 128->256 | 32x32 | 302 M | 31.8% |
| conv3 256->256 | 16x16 | 151 M | 15.9% |
| conv4 256->512 | 16x16 | 302 M | 31.8% |
| conv5 512->512 | 8x8 | 151 M | 15.9% |
| conv6 512->512 | 4x4 | 38 M | 4.0% |
| fc1, fc2 | - | 2.1 M | 0.2% |
| Total | | ~949 M | |

Each layer's backward costs one weight-gradient convolution plus one error convolution through B (conv1 has no error convolution). Backward is about 1,895 M MACs per image, so a step is about 2,845 M MACs. Consequences:
- Only whole-layer or whole-sample skipping saves time on cuDNN. Unstructured sparsity does not (see the companion report, which found no measured GPU speed-up from activation or error sparsity).
- Stopping learning in conv1+conv2 removes conv2's weight gradient, conv2's error convolution and conv1's weight gradient: ~608 M MACs, **32% of the backward, 21% of a step**. Adding conv3 raises this to ~910 M, 48% of the backward and 32% of a step.
- Skipping a sample entirely (no forward, no backward) saves 100% of that sample's cost. Skipping only its backward saves about two thirds.

### 0.2 Why top-k "surprise gating" failed with BatchNorm (inference)

The BatchNorm backward for sample i in a batch of N is

    dx_i = (gamma / sigma) * ( g_i - mean_j(g_j) - xhat_i * mean_j(g_j * xhat_j) )

If the output errors of the 50-70% "unsurprising" samples are set to zero, then from the first BN layer downward those samples still get a non-zero error, `-(gamma/sigma)(mean g + xhat_i * mean(g xhat))`. They keep contributing to every lower layer's weight update, with an error that is not their own. The mean terms are also diluted by the zeros. So top-k gating inside a BN batch is not "only surprising samples learn". It is "surprising samples learn, and everyone else receives a smeared copy of their error". There is also no compute saving, because the batch is still full size.

Two designs avoid this. (a) Build **full batches out of the selected samples**, so that BN statistics and the BN backward involve only the samples that learn (Selective-Backprop does this, Section 1). (b) Keep every sample but use **graded weights with mean 1**, so the total error signal is not diluted (Section 2). Option (a) also saves compute. Option (b) does not.

---

## 1. Surprise-prioritised replay: select which samples enter a batch (dopamine / novelty / prioritised hippocampal replay)

**Biological basis.**
- Midbrain dopamine neurons signal reward prediction error, a graded "surprise" signal that gates cortico-striatal plasticity ([Schultz, Dayan & Montague 1997, Science](https://doi.org/10.1126/science.275.5306.1593)).
- Three-factor learning rules: a Hebbian eligibility term is turned into a weight change only when a neuromodulator arrives ([Frémaux & Gerstner 2016, Front. Neural Circuits](https://doi.org/10.3389/fncir.2015.00085); [Gerstner et al. 2018](https://doi.org/10.3389/fncir.2018.00053)).
- Hippocampal replay is not uniform. Reward and surprise bias which experiences are replayed. [Mattar & Daw 2018, Nat. Neurosci.](https://doi.org/10.1038/s41593-018-0232-z) model replay order as prioritisation by expected gain. Replay itself: [Wilson & McNaughton 1994, Science](https://doi.org/10.1126/science.8036517).

**ML implementations (reported).**
- **Selective-Backprop (SB)** ([Jiang et al. 2019](https://arxiv.org/abs/1910.00762)). Each sample is kept with probability P = (percentile of its loss among recent losses)^β. Kept samples go into a buffer, and a backward pass runs once the buffer holds a full batch of 128. The paper says SB "works in tandem with ... batch normalization" with no special handling. Selectivity was 33% on CIFAR-10 and 50% on CIFAR-100. On CIFAR-10 (Wide ResNet, cutout, batch 128; baseline final error 2.96%), wall-clock speed-ups to reach 1.1x / 1.2x / 1.4x the baseline's final error were **SB 1.4x / 1.2x / 1.5x** and **Stale-SB 1.5x / 2.0x** (no entry at 1.1x). Stale-SB reuses losses from earlier forward passes. With refresh every n=3 epochs it "avoids approximately half of all forward passes" and is 26% faster than SB. The headline "up to 3.5x" is the SVHN result, not CIFAR. SB cut backward passes by ~70% on SVHN.
- An independent third-party run (MosaicML Composer, ResNet-56 CIFAR-10) gave a much smaller gain: 35m33s to 32m36s, accuracy 93.16% to 93.32% ([Composer method card](https://github.com/mosaicml/composer/blob/v0.2.4/docs/source/method_cards/selective_backprop.md)).
- **Online batch selection** ([Loshchilov & Hutter 2015](https://arxiv.org/abs/1511.06343)): sampling by rank of the last-seen loss sped up AdaDelta and Adam "by a factor of about 5" on MNIST.
- **Importance sampling** ([Katharopoulos & Fleuret 2018, ICML](https://arxiv.org/abs/1803.00942)): at a fixed wall-clock budget, test error improved by 5-17% across tasks. On CIFAR-10 every loss-based variant gave some speed-up. On CIFAR-100 only their gradient-norm upper bound converged faster, and plain loss-based sampling did not.
- **RHO-LOSS** ([Mindermann et al. 2022, ICML](https://proceedings.mlr.press/v162/mindermann22a.html)): selects by training loss minus a hold-out model's loss. It reports 18x fewer steps on Clothing-1M, a noisy web dataset, which does not generalise to clean CIFAR. It needs a separately trained model, and an independent audit counts that overhead ([Kaddour et al. 2023](https://arxiv.org/abs/2307.06440)).

**Mapping onto our rule (one change).** Keep a per-sample loss table. Our forward already computes the loss, so recording it is free. At each epoch, keep sample i with probability `max(p_floor, percentile_i^β)` (for example p_floor = 0.1 and β chosen so that about 50% are kept). Build full batches of 128 from the kept samples only. Kept samples get their loss refreshed. Skipped samples keep their stale loss, and the floor makes sure every sample is eventually re-measured. This is "Stale-SB" without the extra selection forward pass. The learning rule itself (KP backward, B update) is unchanged. Only the decision of which experiences get replayed changes.

**Applies to backprop?** Yes, identically. It is a data-stream change.

**Expected effect (inference).**
- Compute: with ~50% kept, an epoch costs ~50% of the forward and backward passes. Steps-to-target per *sample processed* should fall. The paper's CIFAR-10 numbers suggest 1.2-2.0x to a loose target and less to a tight one.
- Because it applies equally to both rules, it will not change the KP-vs-backprop gap. It lowers both totals.
- Risks: (1) The cosine schedule must be defined in steps actually taken, otherwise the learning rate decays in half the steps. (2) In epoch 1 all losses are unknown, so epoch 1 must be uniform. In an 8-epoch run that leaves 7 selective epochs. (3) Hard-sample focus can hurt CIFAR-100 (Katharopoulos). (4) BN statistics come from a harder-than-average subset. The running statistics used at evaluation are still updated by these batches only, so check evaluation accuracy and not just training loss.
- Why this can work where top-k failed: batches are full and contain only learning samples, so the BN coupling in 0.2 does not mix in non-learning samples.

---

## 2. Graded per-sample neuromodulation (loss-proportional error weighting)

**Biological basis.** Dopamine release scales with the size of the prediction error ([Schultz et al. 1997](https://doi.org/10.1126/science.275.5306.1593)). Noradrenaline and acetylcholine signal unexpected and expected uncertainty, and models have them scale learning ([Yu & Dayan 2005, Neuron](https://doi.org/10.1016/j.neuron.2005.04.026)). In visual cortex, ocular-dominance plasticity needs both acetylcholine and noradrenaline. Removing both blocks it ([Bear & Singer 1986, Nature](https://doi.org/10.1038/320172a0)). Acetylcholine is linked to boosting plasticity during encoding of novel input ([Hasselmo 2006, Curr. Opin. Neurobiol.](https://doi.org/10.1016/j.conb.2006.09.002)). Plasticity is therefore modulated continuously, not switched on and off.

**ML implementations (reported).** No CIFAR-scale CNN paper that I found reports *faster convergence* from loss-proportional sample weighting (as opposed to sampling) on clean data. The closest evidence is Katharopoulos & Fleuret above: loss-based importance does not help on CIFAR-100. Focal loss (weights ∝ (1-p_y)^γ) was designed for class imbalance in detection, not for speed.

**Inference about our rule.** The output error `softmax - onehot` is already a graded per-sample surprise signal. Its norm is near 0 for confident correct samples and near sqrt(2) for confident wrong ones. Cross-entropy therefore already contains "dopamine-scaled" plasticity. Extra weighting changes the *relative* emphasis, not whether surprise is used at all.

**Mapping (one change).** Before the first B layer, set `e_i <- w_i * e_i` with `w_i = clip((loss_i / mean_batch loss)^α, 0.25, 4)`, then renormalise so mean(w) = 1. Use α = 0.5. Treat w as a constant (it is not differentiated).

**Applies to backprop?** Yes, exactly: `loss = mean(w_i.detach() * CE_i)`.

**Expected effect (inference).** No per-step saving. Small or zero change in steps-to-target on CIFAR-10, and possibly slightly worse because noisy, hard samples get more weight. Its main value is as a **diagnostic** for the top-k failure. If graded weights with mean 1 are neutral while top-k was harmful, the cause was dilution plus BN smearing (Section 0.2), not surprise weighting as such. That is useful before investing in Section 1.

---

## 3. Global neuromodulatory gain set by surprise or volatility

**Biological basis.** Humans adapt their learning rate to how volatile the environment is, and anterior cingulate activity tracks that volatility ([Behrens et al. 2007, Nat. Neurosci.](https://doi.org/10.1038/nn1954)). Noradrenaline as a "network reset" signal after unexpected change ([Bouret & Sara 2005, Trends Neurosci.](https://doi.org/10.1016/j.tins.2005.09.002)). Yu & Dayan 2005 as above.

**ML implementations.** Learning-rate adaptation from the loss or gradient statistics exists (for example hypergradient descent, [Baydin et al. 2018](https://arxiv.org/abs/1703.04782)), but I found no CIFAR CNN result where a loss-surprise learning-rate multiplier beats a tuned cosine schedule. I did not extract numbers from Baydin et al.

**Mapping (one change).** `lr_t = lr_cosine(t) * clip((L_t / EMA(L))^α, 0.5, 2)`, where L_t is the batch loss.

**Applies to backprop?** Yes.

**Expected effect (inference).** Weak. With i.i.d. shuffled CIFAR batches the batch-loss ratio is mostly sampling noise around 1, so the multiplier adds noise to the learning rate. Biology uses this for non-stationary environments, and supervised CIFAR is stationary. Low priority, and listed last in the shortlist.

---

## 4. Critical periods: early layers stop learning first (progressive freezing)

**Biological basis.** Monocular deprivation changes ocular dominance in kitten visual cortex only within an early window ([Hubel & Wiesel 1970, J. Physiol.](https://doi.org/10.1113/jphysiol.1970.sp009022)). The window opens and closes as parvalbumin-positive inhibitory circuits mature, and closure is actively maintained by "brakes" such as perineuronal nets and myelin-related signals ([Hensch 2005, Nat. Rev. Neurosci.](https://doi.org/10.1038/nrn1787)). Critical periods run on different timescales in different brain areas and functions, with primary sensory functions generally earlier ([Reh et al. 2020, PNAS](https://doi.org/10.1073/pnas.1820836117)). This is the biological basis for "freeze low layers first, keep high layers plastic".

**ML implementations (reported).**
- [Achille, Rovere & Soatto 2019, ICLR](https://arxiv.org/abs/1711.08856): blurring images during an early window of training causes a permanent deficit (up to about 3x the error if not removed in the first 40-60 epochs). Fisher information rises and then falls early in training. A 2025 follow-up reports that resetting the learning rate removes most of the deficit ([arXiv 2506.15954](https://arxiv.org/abs/2506.15954)), so the "window" depends on the learning-rate schedule.
- [Raghu et al. 2017, SVCCA, NeurIPS](https://arxiv.org/abs/1706.05806): representations converge bottom-up, lower layers first. They propose "freeze training", freezing layers in order to save compute.
- [FreezeOut, Brock et al. 2017](https://arxiv.org/abs/1706.04983): layer-wise cosine schedules that reach zero early for low layers. Up to 20% wall-clock saving with up to a 3% relative error increase on CIFAR DenseNets. The abstract reports no loss on ResNets and **no gain on VGG** (abstract claim. I did not verify the VGG detail in the full text).
- [Egeria, Wang et al. 2023](https://arxiv.org/abs/2201.06227): freezing guided by a reference model gives 19-43% training speed-ups (reported in the companion report).
- [airbench, Jordan 2024](https://arxiv.org/html/2404.00498v1): the first layer is set to patch-whitening filters and never trained. Its biases train for 3 epochs and are then frozen "to increase backward-pass throughput". The whitening initialisation as a whole "more than doubles training speed" (94% in 21 epochs vs 45). The share due to freezing alone is not reported.

**Mapping (one change).** At the start of epoch E (for example E = 5 of 8), stop all plasticity in conv1+conv2: no weight gradient, no B update, no BN-affine update, and no error convolution into conv1. The error then stops at conv3's input. BN running statistics keep updating in the forward pass. The forward is unchanged.

**Applies to backprop?** Yes. Set `requires_grad=False` on conv1/conv2/BN1/BN2 parameters, and autograd skips their backward automatically.

**Expected effect (inference).** Compute: backward work for the remaining epochs drops by ~32% (Section 0.1), about 21% of step MACs. At E = 5 that is ~8% of the whole run's MACs. At E = 4 it is ~10.5%. Real time saved will be a bit higher, because the BN and ReLU backward at 32x32x256 are memory-bound and are skipped too. Accuracy risk: at epoch 4 of an 8-epoch cosine run, the learning rate is still half its peak, and these layers are still moving. FreezeOut's VGG result is a warning. A cheaper first run is E = 6 (lr already about 15% of peak). KP-specific note: freezing also removes the B update and the B convolution for those layers, and B-W alignment in frozen layers stops mattering. A "plasticity closes when the layer has settled" trigger (freeze when the relative weight change per epoch, ||ΔW||/||W||, falls below a threshold) is the closer biological analogue. It is a second experiment, not the first.

---

## 5. Multi-timescale consolidation: fast weights plus slow weights (Lookahead / weight averaging)

**Biological basis.**
- Synaptic tagging and capture: early, labile potentiation becomes long-lasting only if plasticity-related proteins arrive later, so changes are consolidated on a slower timescale ([Frey & Morris 1997, Nature](https://doi.org/10.1038/385533a0)).
- Cascade models of synapses with hidden states on several timescales ([Fusi, Drew & Abbott 2005, Neuron](https://doi.org/10.1016/j.neuron.2005.02.001)). A chain of coupled variables, fast to slow, where the visible weight is the fastest variable ([Benna & Fusi 2016, Nat. Neurosci.](https://doi.org/10.1038/nn.4401)). These models were built to maximise memory lifetime, not convergence speed.

**ML implementations (reported).**
- **Lookahead** ([Zhang, Lucas, Hinton & Ba 2019, NeurIPS](https://arxiv.org/abs/1907.08610)): fast weights take k inner steps, then slow weights move a fraction α toward them, and the fast weights reset to the slow ones. The paper reports improvements for SGD and Adam on CIFAR-10/100 and ImageNet. I did not extract numbers.
- **airbench** ([Jordan 2024](https://arxiv.org/html/2404.00498v1)), CIFAR-10 CNN, the most directly relevant measurement: adding Lookahead **reduced training from 13.5 to 12.0 epochs to reach 94%** (5.1 to 4.6 A100-seconds), i.e. 11% fewer epochs. In the code the slow weights are an exponential moving average updated every 5 steps.

**Mapping (one change).** Every k = 5 steps: `W_slow += α (W_fast − W_slow); W_fast = W_slow`, with α = 0.5, and the **same operation on B with the same α**. Inference: these are linear operations applied identically to W and B, so the KP identity is kept. W − B still evolves independently of the data, as a mix of its decayed fast and slow copies, and alignment is not broken. Momentum buffers can be left as they are (airbench's choice. Check the code).

**Applies to backprop?** Yes. Apply it to W only.

**Expected effect (inference).** About 5-15% fewer steps to a fixed CIFAR-10 target, based on airbench's 11%. The per-step cost is one vector add per parameter every 5 steps, which is negligible. It should help both rules about equally. It may help KP a bit more early on, because averaging damps the step-0-to-50 transient where our update is badly aligned (cosine ~0 to 0.87). That is a guess to test on CIFAR-100 epochs 1-3. BN running statistics are computed with the fast weights, so evaluate after a sync step. Recomputing BN statistics is not needed if every evaluation happens right after a sync.

---

## 6. Metaplasticity: per-synapse or per-neuron adaptive learning rates

**Biological basis.** Metaplasticity is "the plasticity of synaptic plasticity": past activity changes how easily a synapse changes later ([Abraham & Bear 1996, TINS](https://doi.org/10.1016/S0166-2236(96)80018-X); [Abraham 2008, Nat. Rev. Neurosci.](https://doi.org/10.1038/nrn2356)). In BCM theory, the potentiation/depression threshold slides with the neuron's recent average activity ([Bienenstock, Cooper & Munro 1982, J. Neurosci.](https://doi.org/10.1523/JNEUROSCI.02-01-00032.1982)). Bayesian plasticity: synapses track their own uncertainty, and more uncertain weights learn faster ([Aitchison et al. 2021, Nat. Neurosci.](https://doi.org/10.1038/s41593-021-00809-5)). The preprint says the rule recovers state-of-the-art adaptive optimisers. It does not name Adam in what I read.

**ML implementations (reported).**
- Adaptive per-parameter optimisers are the ML form of this. On VGG+BN CIFAR-10, SGD reached **7.65% ± 0.14** test error and the best adaptive method, RMSProp, **9.60% ± 0.19**. Adaptive methods led early, and SGD overtook them from about epoch 50 ([Wilson et al. 2017, NeurIPS](https://arxiv.org/abs/1705.08292)).
- **Nero** (per-neuron, not per-synapse: each neuron's weights are kept zero-mean and unit-norm, and each update is a rotation of about the step size) ([Liu, Bernstein, Meister & Yue 2021, ICML](https://arxiv.org/abs/2102.07227)). CIFAR-10, 200 epochs, validation top-1 error: VGG-11 without BN **Nero 11.16% vs SGD 12.61%, Adam 12.86%**. ResNet-18 with BN **Nero 5.75% vs SGD 7.75%, Adam 5.93%**. Per-neuron state needs about the square root of the memory of per-synapse state, and the normalisation needs no communication between neurons. Their SGD ResNet-18 baseline (7.75%) is weak relative to the usual ~5%, so the margin is probably overstated.
- Synaptic intelligence ([Zenke, Poole & Ganguli 2017](https://arxiv.org/abs/1703.04200)), EWC ([Kirkpatrick et al. 2017](https://doi.org/10.1073/pnas.1611835114)) and metaplastic BNNs ([Laborieux et al. 2021, Nat. Commun.](https://doi.org/10.1038/s41467-021-22768-y)) all *reduce* the learning rate of important weights to prevent forgetting across tasks. On a single stationary task this can only slow learning. **Not candidates for speed.** The same holds for the Fusi/Benna cascade models (memory lifetime, not convergence).

**Inference on BCM.** In a conv-BN-ReLU network, BN already subtracts a running activity mean before the nonlinearity, which acts like a sliding threshold. A BCM-style learning-rule term would mostly duplicate this.

**Mapping (one change).** Per-output-channel normalised update (a "Nero-lite" that does not project the weights): for output channel j of layer l, `Δ_lj = −η · ||W_lj|| · m_lj / (||m_lj|| + ε)`, where m is the momentum-filtered KP update. Apply the same Δ to B (computed from W's norms) so the KP identity holds. Full Nero also projects W onto zero-mean, unit-norm. Applying that projection to W and B separately would break the identity, so leave it out.

**Applies to backprop?** Yes, with m being the true gradient.

**Expected effect (inference).** Uncertain, possibly negative in 8 epochs at a tuned SGD learning rate. Its specific value for KP is that it removes update *magnitude* from the picture: our middle conv layers' updates are 0-13% larger than the true gradient, and per-channel normalisation discards that difference. Because conv weights in front of BN are scale-invariant ([van Laarhoven 2017](https://arxiv.org/abs/1706.05350)), a 13% larger step is like a 13% higher learning rate in that layer, which is a small effect. So I expect a small effect on the gap. It needs its own learning-rate tuning (Nero's best was 0.01), which makes it a mini-sweep, not a single run.

---

## 7. Homeostatic synaptic scaling

**Biological basis.** When activity is blocked or raised for days, cortical neurons scale all their excitatory synapses up or down by the same factor, bringing firing rates back to a set point ([Turrigiano et al. 1998, Nature](https://doi.org/10.1038/36103); review [Turrigiano 2008, Cell](https://doi.org/10.1016/j.cell.2008.10.008)). Divisive normalisation as a canonical cortical computation ([Carandini & Heeger 2012, Nat. Rev. Neurosci.](https://doi.org/10.1038/nrn3136)).

**ML relations.**
- BatchNorm, LayerNorm and GroupNorm are fast forward-pass analogues of this (normalising activity), and divisive normalisation is a per-sample version. GroupNorm removes the coupling between samples: on ImageNet ResNet-50 it is within about 0.5% of BN at normal batch sizes and has 10.6% lower error than BN at batch 2 ([Wu & He 2018](https://arxiv.org/abs/1803.08494)). **Replacing BN is a forward-pass change and is outside scope.** It is still the change that would make per-sample gating (Sections 2 and 9) behave as intended, so record it as a later study.
- On the learning-rule side, multiplicative scaling of a neuron's synapses toward a set point is close to per-neuron normalisation of weights or updates. Nero (Section 6) and LARS-style per-layer trust ratios ([You et al. 2017](https://arxiv.org/abs/1708.03888)) are the ML versions. LARS was built for very large batches. At batch 128 I expect no gain.
- KP-specific homeostasis of B (rescale B_l so that ||B_l|| = ||W_l||) is rank 2 in the companion report.

**Mapping / expected effect.** See Section 6 for updates, and the companion report for B scaling. No separate experiment is proposed here.

---

## 8. Sparse plasticity: only some synapses or neurons learn on a given step

**Biological basis.** Winner-take-all through lateral inhibition limits which neurons respond and therefore which synapses meet Hebbian coincidence. Plasticity is also gated in space by the neuromodulator and eligibility terms of three-factor rules ([Gerstner et al. 2018](https://doi.org/10.3389/fncir.2018.00053)). Only a sparse subset of dendritic spines is potentiated by a given learning episode. I did not search for a quantitative primary source on spine sparsity.

**ML implementations (reported).**
- Element-level sparsity (meProp, activation-gradient pruning, ReSprop) gives no measured GPU training speed-up on CNNs. Details and citations are in the companion report.
- ReLU already gates plasticity by activity: the weight gradient is zero wherever the post-ReLU unit is off. BN keeps about 50% of units active.
- Layer-level random freezing: **LISA** ([Pan et al. 2024, NeurIPS](https://arxiv.org/abs/2403.17919)) updates only a random few middle layers per period and matches or beats LoRA in LLM fine-tuning. There is no CNN-from-scratch result.

**Mapping (one change).** "Plasticity dropout" at layer level: on each step, compute the weight gradient (and B update) for each conv layer with probability p = 0.5, scaled by 1/p. Error propagation through B always runs. Saves about half of the weight-gradient work, i.e. ~25% of the backward.

**Applies to backprop?** Yes, by masking weight-gradient computation per layer (needs a custom autograd function or hooks to actually skip the convolution).

**Expected effect (inference).** Probably no net gain from scratch. Each layer gets half as many updates, and the 1/p scaling doubles the variance. Steps-to-target likely rises by about as much as the per-step cost falls. LISA works in fine-tuning, where most layers barely need to move. **Not shortlisted.** The structured version that does make sense is the critical-period freeze (Section 4).

---

## 9. Error-triggered and stop-learning rules

**Biological basis / theory.** "Learning only when necessary": a stop-learning condition switches plasticity off when the postsynaptic neuron's output is already correct, read out from a calcium-like activity variable ([Senn & Fusi 2005, Neural Comput.](https://physiologie.unibe.ch/PublicationPDF/Senn2005NeuralComput_2.pdf); [Brader, Senn & Fusi 2007, Neural Comput.](https://doi.org/10.1162/neco.2007.19.11.2881)).

**ML / neuromorphic implementations (reported).** Error-triggered three-factor learning updates weights only when the error crosses a threshold θ. The 2019 preprint reports that the number of updates "can be reduced hundred-fold" compared with the standard rule ([Payvand et al. 2019](https://arxiv.org/abs/1910.06152)). The JETCAS paper reports fewer updates with a small accuracy loss at one error bound and a larger loss at a tighter one ([Payvand et al. 2020](https://arxiv.org/abs/2011.10852)). These savings count **memristor write events**, where each write costs energy. They are not GPU FLOPs.

**Mapping (one change).** Per sample: set e_i = 0 when ||e_i||∞ < θ (confident and correct). Per layer: skip layer l's weight gradient on steps where ||δ_l|| is below a fraction of its running mean.

**Applies to backprop?** Yes.

**Expected effect (inference).** The per-sample version is a hard gate inside a BN batch, the same failure mode as top-k (Section 0.2), and it saves no GPU compute. Confident samples already have tiny errors, so it also changes the update very little. The per-layer version rarely fires, because layer error norms vary smoothly from step to step. **Not shortlisted for GPU energy.** It matters for an event-driven or memristive hardware story, where the energy is the write count.

---

## 10. Eligibility traces with a delayed neuromodulator

**Biological basis.** In striatal spines, dopamine must arrive within about 0.3-2 s *after* pre/post pairing to enlarge the spine. This is a direct measurement of an eligibility-trace window ([Yagishita et al. 2014, Science](https://doi.org/10.1126/science.1255514)). Theory and reviews: [Gerstner et al. 2018](https://doi.org/10.3389/fncir.2018.00053), [Frémaux & Gerstner 2016](https://doi.org/10.3389/fncir.2015.00085).

**Inference for our setup.** In supervised, i.i.d. training the error arrives in the same step, so no credit has to be bridged across time. The nearest ML counterpart of a decaying trace that sums recent updates is SGD momentum, which we already use (β = 0.9). Delayed or stale error (as in pipelined training) only helps throughput across several devices. **Nothing to test on one GPU.**

---

## 11. Feedback-alignment helpers (summary of the companion report)

**Biological basis / ML.** The weight-transport problem and its fixes: Kolen-Pollack (shared update plus decay) and the weight mirror, a noise-driven phase in which B learns W^T, likened to sleep ([Akrout et al. 2019, NeurIPS](https://arxiv.org/abs/1904.05391)). Weight mirrors were hard to reproduce ([Kunin et al. 2020](https://arxiv.org/abs/2003.01513)).

**Key fact (from Akrout eqs. 13-14, restated in the companion report).** With identical updates and decay, `W(t) − B(t) = (1−λ)^t (W(0) − B(0))` for any data. Our B-W cosine rising from 0.4-0.6 to 0.7-0.98 comes from shared updates piling up on top of the initial difference, not from learning. "Learning B faster than W" is not available inside KP: a larger B learning rate adds a data-dependent term to W − B and breaks the identity. The KP-specific levers are B's initial value (norm-matched or sign-concordant) and the shared decay λ.

**Why this still matters.** Every other mechanism in this note applies to backprop too and does not close the CIFAR-100 lag of 2-6 points in epochs 1-8. Inference: that lag is the remaining *KP-specific* cost in steps-to-target, and the companion report's initialisation and decay experiments are the only ones aimed at it. One of them is in the shortlist as the KP-only row.

---

## 12. Sleep-like downscaling (synaptic homeostasis hypothesis)

**Biological basis.** Wakefulness potentiates synapses overall, and sleep renormalises them downward ([Tononi & Cirelli 2014, Neuron](https://doi.org/10.1016/j.neuron.2013.12.025)). Offline replay during sleep consolidates memories ([Wilson & McNaughton 1994](https://doi.org/10.1126/science.8036517)).

**Inference.** A periodic multiplicative downscale of conv weights in front of BN leaves the forward function unchanged (BN is scale-invariant) and raises the *effective* learning rate as 1/c² ([van Laarhoven 2017](https://arxiv.org/abs/1706.05350)). Scaling W and B together leaves the B-W cosine unchanged, because cosine ignores scale. So a "sleep downscale" phase is a learning-rate change in disguise, and it does nothing for alignment. Offline replay on an i.i.d. dataset is the same as re-sampling data, which Section 1 already covers. **Not shortlisted.**

---

## Ranked shortlist: single-change, 8-epoch experiments

All rows use the same baseline: VGG8B, SGD momentum 0.9, lr 0.1, cosine, batch 128, 8 epochs, same telemetry. Metric: steps (and total sample passes, i.e. MACs) to a fixed validation target, for example 90% on CIFAR-10, plus final accuracy. Every "Both" row needs a matching backprop run, because what matters is the change in each rule's total and in the gap. Expected effects are inference.

| Rank | Single change | Applies to backprop? | Evidence (reported) | Expected effect (inference) | Bio basis |
|---|---|---|---|---|---|
| 1 | **Lookahead on W and B** (k=5, α=0.5, same op on B) | Both | airbench CIFAR-10: 13.5 to 12.0 epochs to 94% | 5-15% fewer steps, ~0 per-step cost. Possibly damps KP's early transient | Fast/slow consolidation, synaptic tagging (Frey & Morris), cascade synapses (Benna & Fusi) |
| 2 | **Stale-loss prioritised replay**: from epoch 2, keep sample i with prob max(0.1, pct_i^β) so ~50% kept, full batches of 128 from kept samples, cosine defined on steps actually taken | Both | SB/Stale-SB CIFAR-10 WRN: 1.2-2.0x wall-clock to 1.1-1.4x final error. Third-party ResNet-56: ~8% time saved | 20-40% fewer sample passes to a loose target. Smaller for a tight target. Avoids the BN problem that sank top-k | Dopamine prediction error, prioritised hippocampal replay (Mattar & Daw) |
| 3 | **Critical-period freeze of conv1+conv2** (W, B, BN affine) at start of epoch 6 (then try epoch 5) | Both | FreezeOut: up to 20% wall-clock on CIFAR, none on VGG (abstract). Egeria 19-43%. airbench freezes layer 1 | −32% backward MACs after the freeze, so −6 to −8% run MACs. Accuracy cost to be measured | Hensch 2005 critical periods. Earlier sensory windows (Reh et al. 2020). Bottom-up convergence (Raghu) |
| 4 | **KP-only: norm-matched or sign-concordant B0** (companion report rows 2/4), run on **CIFAR-100** | No | BioTorch / Moskovitz: initial feedback scale is the main stabiliser | Shrinks the 2-6 point early lag on CIFAR-100. The only row aimed at the KP-specific gap | Developmental wiring, homeostatic scaling of feedback |
| 5 | **Graded per-sample error weighting** w_i ∝ (loss_i/mean)^0.5, clipped [0.25,4], mean 1 | Both | No CIFAR speed-up reported. Loss-based weighting did not help on CIFAR-100 (Katharopoulos) | ~0 effect on steps. Diagnostic: tells whether the top-k failure came from dilution/BN smearing or from surprise weighting itself | Graded dopamine / noradrenaline / acetylcholine modulation (Schultz; Yu & Dayan; Bear & Singer) |
| 6 | **Per-output-channel normalised update** (Nero-lite, no projection), same Δ on B | Both | Nero CIFAR-10 200 ep: ResNet-18 5.75% vs SGD 7.75%. VGG-11 (no BN) 11.16% vs 12.61% | Uncertain in 8 epochs. Removes the 0-13% update-size mismatch in middle layers. Needs a small lr sweep | Synaptic scaling (Turrigiano), metaplasticity (Abraham) |
| 7 | **Global surprise gain on lr**: lr × clip((L_t/EMA L)^0.5, 0.5, 2) | Both | None at CIFAR scale | Probably neutral or harmful (noise on a stationary task). Lowest priority | Volatility-tracking learning rate (Behrens 2007), noradrenaline reset (Bouret & Sara) |

Ordering logic: rows 1-3 have measured CIFAR CNN evidence and cut either steps (1, 2) or per-step compute (3). They will lower backprop's energy too, so report both rules' totals. Row 4 is the only one that can shrink the KP-specific gap. Row 5 is cheap and settles why top-k failed. Rows 6-7 are speculative.

Rows 1, 2 and 3 do not depend on each other and can be combined once each has been measured alone.

**Excluded, with reason:** EWC / synaptic intelligence / cascade-as-optimizer (they slow learning on a single task). Element-level sparse plasticity, and per-sample error-triggered gating (no GPU saving, and BN coupling). Layer-level plasticity dropout (fewer updates offsets the saving). Eligibility traces (already present as momentum). Sleep downscaling (a learning-rate change in disguise under BN). GroupNorm / divisive normalisation (a forward change, out of scope, but it would make per-sample gating behave as intended).

---

## Open checks before running

1. For row 1, confirm that Lookahead's sync applies to B in exactly the same way as to W, and run the KP identity check: log ||(W − B) − (1−λ)^t (W0 − B0)|| over 100 steps. It should stay at floating-point noise level.
2. For row 2, count energy as total forward + backward sample passes, not epochs. Report the fraction of samples kept per epoch.
3. For row 3, time the step before and after the freeze with the profiler. The MAC estimate ignores memory-bound BN/ReLU kernels, which are skipped too.
4. CIFAR-100's early lag (2-6 points) should be checked under rows 1 and 4 at least, since those are the two rows that could change KP's early behaviour.
