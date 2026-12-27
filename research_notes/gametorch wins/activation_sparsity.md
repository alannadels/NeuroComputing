# Activation sparsity in BN-ReLU CNNs: literature notes (2026-11-24)

Context: VGG8B (conv->BN->ReLU), CIFAR-10/100. Backprop arm (Adam) vs layerwise Kolen-Pollack local rule (SGD). Accuracy ties (92.4 vs 92.5), but the local rule uses 567M vs 386M nonzero-input MACs per image (+47%). Plan: add mu * sum_l mean(ReLU out) to both arms.

Tags: **[R]** = reported in the paper (number taken from the paper's text or tables). **[I]** = my own inference, not stated by the paper. **[U]** = from memory or a secondary source, not re-checked against the PDF this session.

---

## 0. Top takeaways

- **[R] Optimizer confound.** Mehta et al. (CVPR 2019) found that BN+ReLU CNNs trained with **Adam + L2** end up with many dead filters (VGG-16/CIFAR-10: 86% of filters inactive at 7.2% error), while **SGD** with the same L2 gives 0% dead filters at good accuracy. Adam learns **negative beta and positive gamma**, which makes features more selective. Our backprop arm uses Adam and our rule uses SGD, so part of the 386M vs 567M gap may come from the optimizer, not the learning rule. Control: run backprop with SGD (same schedule as the local arm), or run the local rule with Adam on BN params. https://ar5iv.labs.arxiv.org/html/1811.12495
- **[I] Why BN limits the penalty.** With conv->BN->ReLU, the mean ReLU output of each channel is set almost entirely by BN's (gamma, beta). The BN backward pass removes the mean and scale components of the gradient that flows to the conv weights. A rate penalty therefore reaches the conv weights only through distribution *shape*, and its main lever is beta. This matches the user's hypothesis. It is not a hard block, though: beta can go negative. Adam's per-parameter scaling makes beta move fast; SGD does not. So the same mu has different strength in the two arms.
- **[R] Hoyer beats L1, and thresholds stack on top.** Kurtz et al. (ICML 2020): Hoyer-squared regularization plus FATReLU thresholds raise ImageNet sparsity from 53% to 65% (ResNet50) and from 53% to 67% (ResNet18), with <0.3% top-1 loss. L1 reached only 54-55%. **[I]** Hoyer is scale-invariant, so it cannot be satisfied by shrinking gamma, and it fits BN networks better than L1.
- **[R] No published matched-sparsity Pareto comparison** of a non-backprop rule vs backprop exists for CNNs that I could find. This is a gap we can fill.

---

## 1. Methods that make ReLU CNN activations sparse

### 1a. L1 activation regularization: Georgiadis, CVPR 2019 ("Accelerating CNNs via activation map compression")
- Links: https://openaccess.thecvf.com/content_CVPR_2019/html/Georgiadis_Accelerating_Convolutional_Neural_Networks_via_Activation_Map_Compression_CVPR_2019_paper.html , https://arxiv.org/abs/1812.04056
- **[R]** Loss = E0 + (1/N) sum_n sum_l alpha_l ||x_{l,n}||_1 on **post-ReLU** maps. First and last layers are not penalized. Used for **fine-tuning** pretrained nets (about 90-100 epochs), not training from scratch.
- **[R]** alpha: global 1e-8 ("Sparse") or 1e-7 ("Sparse_v2") for Inception-V3 and ResNet-18/34. MobileNet uses per-layer values of 1e-8 to 15e-8. LeNet-5 uses 0.25e-5 to 5e-5.
- **[R] Table 2** (% nonzero activations, top-1):
  - CIFAR-10 MobileNet-V1: 47.44% -> 29.54% nonzero, 89.17 -> 89.71 (+0.54), "1.61x".
  - ImageNet Inception-V3: 53.78 -> 33.66 nonzero, 75.76 -> 76.14. The more aggressive v2 setting: 25.34 nonzero, 68.94 (-6.8).
  - ImageNet ResNet-18: 60.64 -> 49.51 nonzero, 69.64 -> 69.85. v2: 34.29 nonzero, 68.62 (-1.0).
  - ImageNet ResNet-34: 57.44 -> 46.85 nonzero, 73.26 -> 73.95. v2: 29.62 nonzero, 67.73 (-5.5).
  - MNIST LeNet-5: 53.73 -> 23.16 nonzero, no accuracy loss.
- **[R]** "Speed-up" = baseline nonzero activations / sparse nonzero activations. It is a count proxy, not a measured runtime.
- **[R]** The paper does not discuss BN interaction.
- **[I]** Accuracy falls off a cliff past about 1e-7. Tune mu on a log grid and expect a narrow usable band.

### 1b. Hoyer regularizer + FATReLU: Kurtz et al., ICML 2020 ("Inducing and exploiting activation sparsity for fast inference")
- Links: https://proceedings.mlr.press/v119/kurtz20a.html , PDF https://research-explorer.ista.ac.at/download/9415/9421/2020_PMLR_Kurtz.pdf
- **[R]** Square Hoyer H(v) = (sum|v_i|)^2 / sum v_i^2, applied to each ReLU output. Coefficient 1e-8 (conservative) to 1e-7 (aggressive). Fine-tuning used 10-20 epochs at lr 5e-3. L1 needed 90 epochs to recover accuracy.
- **[R]** FATReLU_T(x) = x if x >= T, else 0. This is a discontinuous threshold and cannot be reproduced by adding a bias. They found it awkward for training from scratch and applied it to pretrained nets.
- **[R]** Per-layer T is set by sensitivity analysis on the train set (binary search, tolerance 0.2% accuracy), then 1 epoch of fine-tuning per step ("dynamic thresholding"). Each layer has a **sharp threshold**: beyond it, retraining cannot recover accuracy (bimodal behaviour). Per-channel thresholds gained only about 2% more sparsity.
- **[R]** Table 1, average activation sparsity on ImageNet (baseline / L1 / Hoyer / Hoyer + boosting):
  - ResNet18: 53 / 55 / 62 / **67%**
  - ResNet50: 53 / 54 / 61 / **65%**
  - MobileNet: 48 / 52 / 58 / **60%**
  - Accuracy loss is <0.3% vs torchvision for all models.
- **[R]** Table 3, natural -> boosted sparsity: 2xWide ResNet50 58 -> 81%. ResNet101 57 -> 79%. 2xWide ResNet101 63 -> 84%. Wider and deeper nets are naturally sparser and can be boosted further.
- **[R]** End-to-end CPU speedup, AVX512 sparse-input conv (CSR): 1.67x (ResNet50) to 2.57x (2xWide ResNet101) vs their own dense implementation. Speedup is "roughly proportional" to activation sparsity.
- **[R]** Natural sparsity is lower in early layers and higher in late layers. Standard deviation across batches is <1%.
- **[I]** Their Figure 1 shows that Hoyer gives a *bimodal* output distribution (zeros plus a separate mode of large values), while L1 shrinks all values toward 0. Hoyer keeps the magnitude of the active units, which is why it costs less accuracy.

### 1c. Top-k / k-winners-take-all
- **Ahmad & Scheinkman 2019, "How can we be so dense?"** https://arxiv.org/abs/1903.11257
  - **[R]** k-WTA replaces ReLU. A boost factor exp(beta*(target - duty_cycle)), with beta = 1.0-1.5, keeps all units in use. Winners are picked on boosted values, but the layer outputs unboosted values. k is raised by 50% at inference. In CNNs, k-WTA comes after maxpool and duty cycles are tracked per filter.
  - **[R]** Sparsity per layer (k/n): MNIST 8.7-33%, GSC 6.7-12.5%. Accuracy (10 seeds):
    - MNIST: dense CNN-2 99.31 vs sparse 99.09
    - GSC: dense 96.37 vs sparse 96.65 vs super-sparse 96.57
    - The sparse nets are more robust to noise.
  - **[R]** BN did not help on MNIST and was needed on GSC. Its position relative to k-WTA is not stated. The arXiv version has no CIFAR results; the ICML-2019 workshop abstract mentions CIFAR-10.
- **Xiao et al., ICLR 2020, "Enhancing adversarial defense by k-WTA"** https://arxiv.org/abs/1905.10510
  - **[R]** ResNet-18 on CIFAR-10, natural training: ReLU 92.9%, k-WTA with 10% active 89.3%, k-WTA with 20% active 91.7%.
  - **[R]** SVHN: ReLU 95.1 vs 92.6 (10%) vs 93.8 (20%). BN kept unchanged (conv->BN->k-WTA).
  - **[R]** When gamma < 0.2, convergence is slow. Fix: incremental schedule that lowers the sparsity ratio by delta and fine-tunes 2 epochs per step.
  - **[I]** Top-k sets density directly (20% density costs about 1.2 points on CIFAR-10 ResNet-18). It sidesteps the BN problem entirely, because density no longer depends on beta. It also gives an exact energy knob for a matched-density comparison. Cost: a per-sample sort, and it is not "learned" sparsity.
- **DASNet (Yang et al., ICTAI 2019)**: dynamic channel-wise WTA giving structured activation sparsity. https://arxiv.org/abs/1909.06964 . **[R]** Abstract claims speedups with negligible loss. I did not extract per-model numbers.

### 1d. Threshold / shifted ReLU
- **FATReLU**: see Kurtz above. ProSparse (Song et al. 2024, LLMs) uses ReLU, then **progressive** L1 (penalty ramped up over stages), then FATReLU with a positive threshold. **[R]** Activation sparsity: 89.32% LLaMA2-7B, 88.80% 13B, 87.89% MiniCPM-1B, with performance "comparable" to the original. https://arxiv.org/abs/2402.13516
- **Shifted ReLU, Mirzadeh et al. 2023 ("ReLU strikes back")** https://arxiv.org/abs/2310.04564
  - **[R]** ReLU(x - b) with a constant b chosen from the pre-activation distribution. Example: b = 1 would zero about 95% of Llama pre-activations. Claimed up to about 90% sparsity at ReLU-level accuracy. FLOPs/token: Falcon 6.6 -> 2.2 G, Llama 6.6 -> 2.9 G.
  - **[R] Relevant to BN:** ReLU inserted *after LayerNorm/RMSNorm* (stage 2) reaches only **50-56%** sparsity on QKV/up-proj inputs. FFN down-proj inputs (ReLU on a learned linear projection, no norm in between) reach 94-97%.
  - **[I]** This is the clearest published evidence that a normalization right before ReLU pins sparsity near 50%. RMSNorm in Llama has no learnable shift, so nothing moves the threshold.

### 1e. Natural sparsity / "lazy neuron": Li et al., ICLR 2023 https://arxiv.org/abs/2210.06313
- **[R]** Fraction of nonzero post-ReLU MLP activations: T5-Base 3.0% (layers range 1.1-12%), ViT-B/16 6.3%. At initialization it is about 50%. Larger models are sparser. Sparsity also appears with random labels, random images, or unlimited data. It is not caused by dead neurons.
- **[R]** Top-k ViT on ImageNet: k = 128 gives 74.83% vs 74.85% vanilla, better accuracy under label noise, and better calibration.
- **[R] Mechanism (Thm 3.1):** with random last-layer weights, the expected gradient of the loss with respect to a *positive* activation is positive, for both CE and MSE. Gradient descent therefore pushes active units down. So the sparsity comes from training dynamics.
- **[R]** The visible text has no CNN/BN results. These are transformer MLPs with LayerNorm *before* the up-projection, so the ReLU input is not normalized. **[I]** BN-ReLU CNNs do not show this effect (Kurtz: about 50-60% natural sparsity), which fits BN pinning the pre-ReLU mean.
- **[I] Q3 relevance:** the downward push on positive activations comes from the backprop gradient through W^T. KP feedback converges toward W^T, so it should eventually inherit the push. Early in training, or under pure FA with random B, the sign argument does not hold. That could explain denser codes from local rules.

### 1f. Learned thresholds (CNNs)
- **[R]** Zebra (Shih & Chang, ISCAS 2020): learned per-layer/per-channel thresholds for zero-block activation sparsity, with an L2 pull toward a target threshold, on ResNet-18 CIFAR-10. I did not extract numbers. Found via search: https://par.nsf.gov/servlets/purl/10232523 (unverified that this link is the Zebra paper).
- **[R]** In SNNs, Datta et al. 2022 ("Hoyer regularizer is all you need for ultra low-latency SNNs") set a trainable clip/threshold equal to the Hoyer extremum of the activation map: about 5.5x fewer FLOPs than BNN/adder nets at similar accuracy (authors' claim). https://arxiv.org/abs/2212.10170
- **[I]** In conv->BN->ReLU, a learned per-channel threshold is exactly equivalent to -beta/gamma, so it adds nothing beyond beta. That is a hint: **the threshold is already learnable via beta, but BN re-centres the input to the threshold.** FATReLU differs because it is discontinuous: there is no output between 0 and T.

---

## 2. BatchNorm x activation-sparsity penalties

### Evidence found
- **[R] Mehta et al., CVPR 2019, "On implicit filter level sparsity in CNNs"** https://ar5iv.labs.arxiv.org/html/1811.12495
  - Setting: BN+ReLU nets. A feature is dead if its BN |gamma| < 1e-3 or its activation is never > 1e-12.
  - BasicNet on CIFAR-10, % dead / test error:
    - SGD L2 1e-4: **0% / 11.8**
    - Adam L2 1e-4: **70% / 10.5**
    - Adam L2 1e-3: 83% / 13.1
    - Adam WD 1e-4: 40% / 11.2
    - SGD L2 1e-3: 27% / 21.8
  - VGG-16 on CIFAR-10 with Adam: **86% of filters dead, 7.2% error**. CIFAR-100: 76% dead, 29.2% error. For comparison, explicit pruning (Li et al.) gets 37% at 6.6% error.
  - Larger batches give less sparsity (Adam CIFAR-100: batch 20 -> 57% dead, batch 160 -> 29%). Lowering gamma's learning rate 10x cuts sparsity from 46% to 33%. Leaky ReLU barely changes it (41%).
  - Mechanism (authors): the regularizer dominates when the loss gradient is small. With ReLU, a selective feature gets gradient on few inputs, so L2 shrinks its gamma to 0. **Adam learns negative beta and positive gamma, which makes features more selective.** Adam's per-parameter scaling amplifies L2 in this low-gradient regime.
  - **No ablation without BN.**
  - **[I]** This is *filter-level* (structured) sparsity, which a zero-skipping MAC counter also credits. The paper shows that (optimizer, L2 vs decoupled WD, batch size, BN-parameter learning rate) each move activation density a lot at fixed accuracy. **All of these must be matched between arms before blaming the learning rule.**
- **[R] Network Slimming (Liu et al., ICCV 2017)**: an L1 penalty on BN gamma (not on activations) for channel pruning. As cited in Mehta's table: VGG-19 CIFAR-10, 70% of channels pruned, 6.3% error. https://arxiv.org/abs/1708.06519 . **[I]** In BN nets, sparsity is usually induced through the BN parameters. That is consistent with BN params being the effective lever.
- **[R] "Impact of BN on CNN representations" (2025)** https://arxiv.org/html/2501.14441v1 : BN makes VGG-16/CIFAR-10 *sparser* overall and keeps late layers sparse, but makes an MNIST CNN *less* sparse. Conclusion: BN "neither consistently induces nor prevents sparsity". Results are given only as figures.
- **[R] Mirzadeh 2023** (above): ReLU directly after a norm layer gives about 50-56% sparsity, vs >94% without one.
- **[R] SNN normalization (analogous to BN vs adaptive threshold):**
  - BNTT analysis: BN effectively changes the firing threshold by sqrt(sigma^2 + eps)/gamma, so a low gamma means fewer spikes. Source: https://pmc.ncbi.nlm.nih.gov/articles/PMC8695433/
  - tdBN scales pre-activations to the threshold to "maintain a reasonable firing rate": https://cdn.aaai.org/ojs/17320/17320-13-20814-1-2-20210518.pdf
  - Ikegawa et al. 2022 (arXiv only) use **normalization without mean subtraction** (divide by the root of the second raw moment) to suppress excessive firing: https://arxiv.org/html/2203.01544v1 . Only N-MNIST/F-MNIST, and the firing-rate numbers are in figures only.
  - **[I]** These are all cases where normalization acts like an adaptive threshold that holds the firing rate fixed. That is the same role the adaptive thresholds played in our earlier MLP.

### No direct evidence found
- I found no paper that runs "L1 activity penalty with vs without BN" and reports reduced effectiveness. The claim that BN blocks or limits L1 activity penalties is **[I]**, supported indirectly by Mirzadeh (norm -> ReLU stuck near 50%), Mehta (sparsity flows through beta/gamma), and the SNN normalization-as-threshold analyses.

### [I] Mechanism
- Per channel, BN output = gamma*xhat + beta, where xhat has zero mean and unit variance over the batch. If xhat ~ N(0,1), then E[ReLU] = gamma*phi(beta/gamma) + beta*Phi(beta/gamma) and density = Phi(beta/gamma). The penalty's gradient to the conv weights passes through the BN Jacobian, which projects out the mean and norm directions. Only (gamma, beta) and the *shape* of xhat (skew, heavy tails) can change the density.
- The L1 penalty has a cheap solution: gamma -> small (smaller outputs, same density). Zero-skipping hardware does not benefit from that. Hoyer and top-k avoid it.
- With SGD, beta's step is lr * (penalty grad of about mu * density), which is small. With Adam, beta moves at about lr per step regardless of how small the gradient is. **So the same mu is much stronger in the Adam arm. Match optimizers, or give BN params their own lr.**

### Candidate fixes (all [I] unless noted; ranked by how cleanly they test the hypothesis)
1. **Count density, not magnitude.** Use a Hoyer penalty (scale-invariant) or a penalty on a smooth surrogate of P(x > 0), e.g. mean sigmoid(k * (gamma*xhat + beta)). Either one blocks the gamma -> 0 shortcut.
2. **Remove BN's free threshold:** fix beta at a negative constant (e.g. beta = -c*gamma, giving density Phi(-c)), or init beta negative. Mehta [R] reports that Adam *learns* negative beta, and that this goes with selective features and good accuracy. Then density is set by hand and the penalty is not needed. A cleaner test: freeze beta at 0 in both arms, then sweep the fixed shift c. This makes density *equal by construction* across arms, so the accuracy gap at each c is the comparison we want.
3. **BN without centering** (scale-only / RMS-style, mean not subtracted, conv bias on): the mean of the pre-activation is then set by the weights, so the penalty acts through the weights as in a non-BN net. SNN precedent: Ikegawa 2022. Risk: training stability. CIFAR VGG without mean subtraction is untested in the literature I found.
4. **Penalize before BN (the conv output):** this does nothing useful, because BN undoes any shift. Do not do this.
5. **FATReLU post-hoc** (Kurtz): a threshold T_l per layer after training, chosen by sensitivity analysis with 0.2% tolerance. Training-free, applies to both arms equally, and gives a Pareto curve without retraining.
6. **Top-k per channel/location** (Xiao 2020): density is fixed exactly, independent of BN.

---

## 3. Do FA / KP / local rules give denser or sparser representations?
- **[R] Forward-Forward (Tosato et al., TMLR 2025)** https://arxiv.org/abs/2305.18353 . MLP, 3 hidden ReLU layers.
  - Hoyer sparsity for layers 1/2/3 on CIFAR-10:
    - FF: 0.77 / 0.73 / 0.57
    - BP with the FF goodness loss: 0.75 / 0.93 / 0.14
    - BP with cross-entropy: 0.48 / 0.30 / 0.16
  - Accuracy: FF 48.4, BP 56.4.
  - FF sparsity comes largely from **strongly negative biases** (MNIST layer-2 mean bias -1.66, vs about 0 for BP). Sparsity is driven by the objective: BP on the FF loss is also sparse.
  - **[I]** Local *objectives* can make codes sparser. KP is not a local objective, though: it approximates the CE gradient.
- **[R] FA error signals are low rank** compared with BP on CIFAR-10 ("Overcoming rank collapse in FA", arXiv 2606.11123). Not measured as sparsity.
- **[R] Lazy-neuron theorem** (above): BP's CE gradient pushes positive activations down. Not tested for FA/KP.
- **[R]** Firing-rate penalties are routinely added to DFA-style SNN rules because "neurons may exhibit high firing rates to achieve lower loss" (SFDFA, arXiv 2403.08804). No spike-count comparison against BP is reported.
- **[R]** The SNN locality benchmark (Lin et al. 2024, arXiv 2402.01782) compares BPTT, e-prop, and DECOLLE on accuracy only. No firing rates.
- **No direct evidence** found for FA/KP vs BP activation density in CNNs. **[I]** Our +47% is new data. Two confounds to rule out first: (a) Adam vs SGD (Mehta), and (b) any difference in weight decay. KP (Akrout et al. NeurIPS 2019, https://arxiv.org/abs/1904.05391) *requires* weight decay on both forward and backward weights for convergence. With SGD that is coupled L2, which in Mehta's data pushes toward sparsity only at large values such as 1e-3.

## 4. Matched-energy / matched-sparsity comparisons of non-BP rules vs BP
- **None found** for CNNs or MLPs with an accuracy-vs-density Pareto curve. Searched FA, KP, DFA, e-prop, FF, Hebbian/SoftHebb, and SNN local-rule benchmarks.
- Closest:
  - Tosato (sparsity reported at different accuracies, not matched).
  - SNN surveys claiming bio-rules have "favorable accuracy-efficiency trade-offs" (arXiv 2506.06750: abstract is qualitative, toy tasks).
  - BPSR (BP + spike-rate regularization, Frontiers 2022, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9047717/), which is BP only.
- Within-BP protocols worth copying (**[R]** method descriptions):
  - Kurtz: per-layer threshold sweep -> sensitivity profile -> pick the largest T within the loss tolerance. Gives a training-free accuracy-vs-sparsity curve for any trained model.
  - Georgiadis: two regularization strengths (1e-8, 1e-7), reporting % nonzero and accuracy per setting.
  - Xiao: sweep the k-WTA sparsity ratio gamma.
- **[I] Suggested protocol:**
  - (i) Sweep mu on a log grid, roughly 6 values, for both arms × 5 seeds. Plot accuracy vs nonzero-input MACs.
  - (ii) On top of every trained model, run a post-hoc FATReLU threshold sweep. Each training run then yields a full curve.
  - (iii) Compare the arms by accuracy at fixed MAC budgets (interpolated along each arm's frontier) and by dominated hypervolume.
  - (iv) Add a matched-by-construction arm: top-k, or a fixed BN shift with beta frozen.
  - (v) Match optimizers (or add BP-SGD) before attributing any difference to the rule.

## 5. Energy metrics and zero-skipping
- **Nonzero-activation count / ratio as a speedup proxy:** Georgiadis [R] reports "speed-up" as nonzero_baseline / nonzero_sparse.
- **Measured wall clock on a sparse-input kernel:** Kurtz [R] uses CSR-compressed input activations with an AVX512 kernel. Speedup is roughly proportional to sparsity, with less gain in early and memory-bound layers.
- **FLOPs with skipped rows:** Mirzadeh [R] counts GFLOPs/token, justified by I/O-bound decoding where FLOPs track latency on A100 (Deja Vu's estimate: about 99.3% of latency is I/O).
- **Zero-skipping accelerators:**
  - Cnvlutin (Albericio et al., ISCA 2016) skips MACs whose input activation is zero. **[R]** Search snippet gives 1.52x average speedup with a broader "ineffectual" policy (near-zero pruning), and EDP improves 1.47x. **[U]** The zero-only speedup is about 1.37x. https://people.ece.ubc.ca/taylerh/doc/cnvlutin_isca16.pdf
  - **[U]** Eyeriss (Chen et al., JSSC 2017) *gates* (does not skip) zero-input MACs and compresses activations with run-length coding. This saves energy but not cycles. Reported PE power saving is about 45%; unverified.
  - **[U]** SCNN (Parashar et al., ISCA 2017) exploits weight and activation sparsity together.
- **SNN-style energy:** SOPs/SynOps = sum over spikes of fan-out. **[U]** The standard per-op constants come from Horowitz, ISSCC 2014 (45 nm): 32-bit float MAC 4.6 pJ, add 0.9 pJ; 32-bit int add 0.1 pJ; 8-bit int mult 0.2 pJ; DRAM access about 640 pJ per 32 bits.
- **Caveats on op-counting:**
  - **[R]** "Reconsidering the energy efficiency of SNNs" (arXiv 2409.08290): most SNN energy papers count only additions and ignore memory access. Once data movement is included, SNNs win only at low T and high sparsity.
  - **[R]** SATA (arXiv 2204.05422): the sparse SNN uses 1.27x *more* total energy than the sparse ANN.
- **[I] For our setting:** "nonzero-input MACs" is the Cnvlutin/Kurtz-style metric and is defensible.
  - Report it per layer, because early VGG8B layers dominate MACs (conv128->conv256 at 32x32).
  - Report it together with: (a) bytes of compressed activations moved (the memory term), and (b) density per layer.
  - Optionally also report MAC-energy with Horowitz constants.
  - If density gains land mainly in late, cheap layers, the MAC savings will be smaller than the density change suggests. Weight the penalty by each layer's fan-out MACs (mu_l ∝ MACs per output element) so that it targets energy rather than raw activity.

---

## Sources (primary)
- Georgiadis 2019 CVPR: https://arxiv.org/abs/1812.04056
- Kurtz et al. 2020 ICML: https://proceedings.mlr.press/v119/kurtz20a.html
- Ahmad & Scheinkman 2019: https://arxiv.org/abs/1903.11257
- Xiao et al. 2020 ICLR k-WTA: https://arxiv.org/abs/1905.10510
- Li et al. 2023 ICLR lazy neuron: https://arxiv.org/abs/2210.06313
- Mirzadeh et al. 2023 ReLU strikes back: https://arxiv.org/abs/2310.04564
- Song et al. 2024 ProSparse: https://arxiv.org/abs/2402.13516
- Mehta et al. 2019 CVPR implicit filter sparsity: https://arxiv.org/abs/1811.12495
- Liu et al. 2017 Network Slimming: https://arxiv.org/abs/1708.06519
- BN & CNN representations 2025: https://arxiv.org/abs/2501.14441
- Ikegawa et al. 2022 PSP normalization: https://arxiv.org/abs/2203.01544
- Datta et al. 2022 Hoyer SNN: https://arxiv.org/abs/2212.10170
- Tosato et al. FF representations: https://arxiv.org/abs/2305.18353
- Akrout et al. 2019 NeurIPS KP / weight mirror: https://arxiv.org/abs/1904.05391
- SFDFA: https://arxiv.org/abs/2403.08804 ; SNN locality benchmark: https://arxiv.org/abs/2402.01782
- DASNet: https://arxiv.org/abs/1909.06964
- SNN energy reconsidered: https://arxiv.org/abs/2409.08290 ; SATA: https://arxiv.org/abs/2204.05422
- Cnvlutin ISCA 2016: https://people.ece.ubc.ca/taylerh/doc/cnvlutin_isca16.pdf
