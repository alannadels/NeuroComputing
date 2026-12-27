# Speeding up early convergence and B-W alignment in feedback-alignment-family rules (FA, KP, sign-symmetry, weight mirror, DFA), with application to a VGG-style CNN trained with layerwise Kolen-Pollack

Target setting for the "Inferences" bullets: VGG-style conv-BN-ReLU network, CIFAR-10/100, SGD with momentum 0.9, batch 128, layerwise Kolen-Pollack (B <- (1-d)B + dW-style shared update plus decay; W <- W - d*W), no autograd. Our telemetry: update-vs-true-gradient cosine ~0 at step 0, 0.87-0.99 by step 50; B-vs-W cosine 0.4-0.6 early, 0.7-0.98 by epoch 8; final accuracy ties backprop; we reach a target accuracy about 10% later than backprop at equal per-step cost.

Method note: the primary PDFs for Akrout et al. 2019, Moskovitz et al. 2018, Sanfiz & Akrout 2021 (BioTorch) and Kunin et al. 2020 were read page by page, including figures and appendices. Numbers from those four are taken directly from the papers. Items marked "(search snippet only)" were not opened in full and need checking before anyone cites them.

## 1. Feedback initialization (B = W, sign-concordant, scaled) and its effect on early convergence

### Takeaway
In the published work, initialization of B mainly controls gradient scale (whether gradients vanish or explode), not the alignment angle. Sign-concordant initialization (B0 = |B0_random| ⊙ sign(W)) and norm-matched initialization close most of the FA-to-BP gap in deep CNNs. Nobody has published a study of B initialization for Kolen-Pollack specifically. Because of the algebra of KP, though, the alignment problem in early training comes entirely from the initial difference W0 - B0. That makes initialization the most direct way to remove the early alignment phase.

### Cited Findings
- **Moskovitz et al. 2018, "Init." method:** feedback weights are set at each step to B_t = |B_0| ⊙ sign(W_t). The magnitudes stay random and fixed, and the signs follow the forward weights. "Strict normalization" (SN) is B_t = ||W_t||_2 · sign(W_t)/||sign(W_t)||_2. Top-1 test error (%):

  | Method | MNIST | CIFAR-10 (LeNet-style) | CIFAR-10 (all-conv, 9 layers) | ImageNet 1 | ImageNet 2 |
  |---|---|---|---|---|---|
  | BP | 0.8 | 17.2 | 11.0 | 79.5 | 45.5 |
  | FA | 1.1 | 26.6 | 35.6 | 95.2 | 94.5 |
  | FA-uSF Init. | 0.7 | 17.6 | 13.1 | 79.6 | 60.1 |
  | FA-uSF SN | 0.7 | 17.7 | 12.6 | 78.9 | 54.4 |
  | DFA | 1.0 | 28.6 | – | – | – |

  All models used Adam. The LeNet-style CIFAR-10 model ran 154 epochs and the all-conv model 256 epochs. — [Moskovitz, Litwin-Kumar & Abbott 2018, arXiv:1812.06488](https://arxiv.org/abs/1812.06488) (Table 1, Sec. 3.1, Sec. 4)
- **Moskovitz et al.:** with a naive initialization, the per-layer ratio of FA gradient norm to BP gradient norm in a 9-layer CNN grows to roughly 2000-8000 over 100 epochs in early layers. With variance-preserving initialization (forward variance 1/n_in, fixed backward variance 1/n_out) the ratio stays around 0.5-2.5. "The most effective initialization is therefore to set the variance of the forward weights as 1/n_in and the variance of the fixed, backward weights as 1/n_out." — [Moskovitz et al. 2018](https://arxiv.org/abs/1812.06488) (Fig. 2, Sec. 5.1)
- **Moskovitz et al.:** with uSF, the angle between the FA signal and the BP gradient "quickly drops below 90°, but then rises slightly and levels off." Final per-layer angles are about 28-70°, versus about 70-90° for plain FA. — [Moskovitz et al. 2018](https://arxiv.org/abs/1812.06488) (Fig. 3, Sec. 5.2)
- **Moskovitz et al.:** fixing each forward layer's L2 norm at its initial value (w_t = ||w_0|| · w_t/||w_t|| after every step) gave FA-uSF ImageNet top-1 error of 51.2% against 46.9% for BP with the same constraint. The constraint "does not substantially affect the performance of BP." — [Moskovitz et al. 2018](https://arxiv.org/abs/1812.06488) (Sec. 5.4, Fig. 4)
- **BioTorch (Sanfiz & Akrout 2021):** of the stabilizing tricks they tried, the two "most impactful" were (a) Xavier-uniform initialization for both W and B, where uSF scales sign(W) by the Xavier std and brSF/frSF use the absolute value of the random B so its sign cannot flip, and (b) the optimizer choice. — [Sanfiz & Akrout 2021, arXiv:2108.13446](https://arxiv.org/abs/2108.13446) (Sec. 4)
- **BioTorch:** initializing W with Kaiming-uniform or N(0,1) while B used Xavier ("mismatched" initialization) hurt alignment. "Adam was able to get a better alignment faster than SGD, and outperforming it in accuracy when there was a mismatch between the initialization methods… the mismatch of initialization compounds with network depth." — [Sanfiz & Akrout 2021](https://arxiv.org/abs/2108.13446) (Fig. 4, Sec. 4.1)
- **BioTorch, CIFAR-10 top-1 error (%):**

  | Method | LeNet SGD | LeNet Adam | ResNet-20 SGD | ResNet-20 Adam | ResNet-56 SGD | ResNet-56 Adam |
  |---|---|---|---|---|---|---|
  | BP | 14.23 | 15.92 | 8.63 | 10.01 | 8.3 | 7.83 |
  | FA | 46.69 | 40.67 | 32.16 | 29.59 | 34.88 | 29.23 |
  | DFA | 54.21 | 37.59 | 45.94 | 32.16 | 38.01 | 32.02 |
  | uSF | 16.22 | 16.34 | 10.05 | 10.59 | 8.2 | 9.19 |
  | brSF | 16.02 | 17.08 | 11.02 | 11.08 | 8.69 | 10.13 |
  | frSF | 16.86 | 16.83 | 11.2 | 11.22 | 9.49 | 10.02 |

  ImageNet ResNet-18 top-1 error: BP 30.39, FA 85.25, DFA 82.45, uSF 34.97, brSF 37.21, frSF 36.5. — [Sanfiz & Akrout 2021](https://arxiv.org/abs/2108.13446) (Tables 2-3)
- **Liao, Leibo & Poggio 2016:** across 15 classification datasets, feedback magnitudes matter little and sign concordance matters a lot. "With random feedback magnitudes and 100% concordant signs" they matched or beat SGD. Performance degrades as the probability of sign concordance drops. — [Liao, Leibo & Poggio, AAAI 2016, arXiv:1510.05067](https://arxiv.org/abs/1510.05067)
- **Akrout et al. 2019, KP convergence:** the identical-update algebra is W(t+1) - B(t+1) = (1-λ)[W(t) - B(t)] = (1-λ)^(t+1)[W(0) - B(0)]. The difference between W and B therefore decays geometrically from its initial value no matter what the data or gradients are. — [Akrout et al., NeurIPS 2019, arXiv:1904.05391](https://arxiv.org/abs/1904.05391) (Sec. 5.1, eqs. 13-14)

### Inferences
- **For KP, initialization is the whole early-alignment problem.** By the algebra above, B_t = W_t - (1-λ)^t (W_0 - B_0). Early misalignment depends on the ratio ||W_0 - B_0|| / ||W_t||. Any B_0 closer to W_0 than an independent random draw shrinks that ratio from step 0. Expected cosines at initialization for Gaussian W_0, as our own calculation:
  - independent random B_0: cos about 0
  - sign-concordant with random magnitude (B_0 = |R| ⊙ sign(W_0)): E|W||R| / sqrt(E W² E R²) = 2/π ≈ 0.64
  - pure scaled sign (uSF-style, B_0 = c·sign(W_0)): sqrt(2/π) ≈ 0.80
  - B_0 = W_0: cos = 1 at all times. This is exact symmetric initialization, so KP then reproduces backprop exactly. It is the least biologically plausible choice, but it is the right upper-bound control.
- **Shrinking B_0 also helps.** Setting B_0 = ε·R_random with small ε makes the residual (1-λ)^t(W_0 - ε R) close to (1-λ)^t W_0. The cosine still depends on ||W_0|| against the accumulated shared updates, so shrinking B_0 alone does not remove the initial-W residual. Shrinking B_0 together with a smaller-norm W_0 (for example a smaller Kaiming gain) shrinks the residual relative to learned updates. The cost is that a tiny B_0 makes early backward signals small, which hurts the effective learning rate in lower layers during the first steps.
- **Our telemetry suggests alignment is not the main cause of the ~10% delay.** Update-vs-gradient cosine reaches 0.87-0.99 within 50 steps, which is under 0.2 of an epoch at batch 128 on CIFAR. A more likely cause is the norm mismatch ||B||/||W|| changing the effective step size per layer early on, which is the Moskovitz/BioTorch gradient-ratio effect. Logging ||B_l||/||W_l|| and the ratio of the KP update norm to the BP gradient norm per layer during the first epoch would test this.
- **Cheapest experiments:** (a) sign-concordant B_0 = |R| ⊙ sign(W_0) with R scaled to match ||W_0|| per layer; (b) B_0 = W_0 as the upper-bound control; (c) norm-matched random B_0 (Xavier for both). Compare steps to the target accuracy.

### Gaps
- I found no paper that varies B_0 for Kolen-Pollack and reports steps or epochs to a target accuracy. Every initialization study found here is about FA or sign-symmetry.
- No study found measures the cosine trajectory over the first few hundred steps. Reported curves are per epoch.

## 2. Ways to speed up alignment: KP decay rate, weight mirroring, larger feedback learning rate, sign-symmetry, Moskovitz tricks, normalization, per-layer learning rates

### Takeaway
On ImageNet, KP aligns B to W much faster and more tightly than weight mirroring: matrix and δ angles reach near zero within 20 epochs. The documented tuning knob is the decay λ: a larger λ speeds alignment "but may hamper learning." Weight mirroring speeds alignment with a dedicated phase in which the network fires noise (2 epochs before training, plus a small amount after each minibatch), but it is very sensitive to its hyperparameters. Kunin et al. found it fails outright on deeper ResNets. Sign-symmetry needs BatchNorm or Batch Manhattan, and it aligns much less well (matrix angles about 45-70°). Adaptive optimizers (Adam) and norm control on the feedback weights are the most consistent ways to speed up alignment and training in FA-type rules.

### Cited Findings
**Kolen-Pollack (Akrout et al. 2019)**
- The KP circuit uses ΔW_{l+1} = -η_W δ_{l+1} y_lᵀ - λW_{l+1} and ΔB_{l+1} = -η_W y_l δ_{l+1}ᵀ - λB_{l+1}. The learning rate and decay are shared between the forward and feedback paths, and each synapse uses only its own pre- and post-synaptic signals. — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391) (Sec. 5.2, eqs. 15-18; Algorithm 2)
- "The Kolen-Pollack network was even more accurate, bringing the matrix and δ angles to near zero within 20 epochs and holding them there" (ResNet-50, ImageNet, Fig. 4c-d). In the figure, both angles start above 15-25° and are near 0 by about epoch 10-15. — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391) (Fig. 4, p. 7)
- "With KP, the matrix B converges to Wᵀ at a rate that depends on λ… A big λ speeds up alignment, but may hamper learning, and at present we have no proof that a good balance can always be found between λ and learning rate η_W." — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391) (Sec. 7)
- **Hyperparameters:** λ (L2 weight decay) = 1e-4, Nesterov momentum 0.9, batch 2048 on 32 TPUv2 workers. η_W warmed up linearly over the first 6 epochs (epochs 3-8 for weight mirroring), then cut 10× at epochs 32, 62 and 82. BatchNorm was applied after ReLU. The BN scale σ was copied from the forward to the feedback path, and the mean μ was not needed. — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391) (App. D.1, D.3)
- **ImageNet top-1 error (%), standard errors in parentheses:**

  | Model | WM | KP | FA | SS | BP |
  |---|---|---|---|---|---|
  | ResNet-18 | 30.2(7) | 29.2(4) | 97.4(2) | 39.2(4) | 30.1(4) |
  | ResNet-50 | 23.4(5) | 23.9(7) | 98.9(1) | 33.8(3) | 22.9(4) |

  With BN before ReLU, SS improved to 37.8% (ResNet-18) and 32.6% (ResNet-50). That BN placement "made little difference" to the other four methods. — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391) (Sec. 6)

**Weight mirroring (Akrout et al. 2019)**
- In mirror mode, layer l fires zero-mean noise y_l. The feedback synapses learn by Hebbian update ΔB_{l+1} = η_B δ_l δ_{l+1}ᵀ, where δ_l = y_l. Then E[ΔB] ≈ η_B σ² φ' Wᵀ, and with weight decay B converges to a positive multiple of Wᵀ. — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391) (Sec. 4.2-4.3, eqs. 5-12)
- **Schedule:** "Each weight-mirror network spent its first two epochs entirely in mirror mode, bringing its initial, random weights into alignment. Thereafter, it did a small amount of mirroring after each minibatch." Settings were η_B = 0.1, λ_WM = 0.5, and the noise was N(0,1) per unit across 2048 samples, with the post-ReLU mean subtracted. — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391) (App. D.2)
- **WM matrix angles:** below 12° in all layers, and below 6° later for every layer except the final fully connected one. Angles grew between epochs 2 and 10 and stayed high until epoch 32, "because during this period the learning rate η_W was large… and mirroring didn't keep the B's matched to the fast-changing W's." δ angles stayed below 25°. — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391) (Sec. 6, Fig. 4a-b)
- **Kunin et al. 2020** re-implemented WM and reached 63.5% top-1 accuracy on ResNet-18 ImageNet, against 69.73% reported by Akrout. A search over 824 hyperparameter settings gave 64.07%. Using the ResNet-18 hyperparameters, WM "failed entirely" on ResNet-50/101/152, with the loss becoming NaN within the first few thousand steps. — [Kunin et al., ICML 2020, arXiv:2003.01513](https://arxiv.org/abs/2003.01513) (Sec. 4, Table 3, Fig. 3)
- **Kunin et al., why WM is unstable:** the symmetric component of (w, b) is stable only when λ_WM = x_l² (input variance). It grows if λ_WM < x², and it collapses if λ_WM > x². Weight scatter plots after 5 epochs show B diverging in conv1, aligned in an intermediate layer, and collapsing in the dense layer. The Gaussian-noise inputs in WM work because they set x² ≈ λ_WM. — [Kunin et al. 2020](https://arxiv.org/abs/2003.01513) (Sec. 4, Fig. 2)
- **Kunin et al., fixes:** an adaptive optimizer for the feedback weights, local normalization in the backward path, or adding an Oja-style "null" term to make "Information Alignment" (IA): ΔB ≈ η(x_l x_{l+1}ᵀ - B_l x_{l+1} x_{l+1}ᵀ) with decay. ResNet-18 ImageNet top-1 accuracy: IA 67.93%, BP 70.06%, WM+Adam 64.40%. IA stayed near BP across deeper ResNets with fixed hyperparameters. — [Kunin et al. 2020](https://arxiv.org/abs/2003.01513) (Table 3, Fig. 3)
- **Kunin et al., Symmetric Alignment (SA):** SA uses R = α·P_self + β·P_decay, so ΔB ∝ Wᵀ - B. It is non-local, needing a "weight estimation" mechanism. It matches BP with no hyperparameter tuning and no special schedule: ResNet-18 69.84% vs 70.06%, ResNet-50 76.29% vs 76.05%, ResNet-152v2 79.15% vs 79.31%. Kunin et al. state that KP "can be understood in this framework as well" (App. D.3). — [Kunin et al. 2020](https://arxiv.org/abs/2003.01513) (Sec. 3.2, 5, Table 4)

**Sign-symmetry and normalization**
- **Liao et al. 2016:** asymmetric backprop variants explode or vanish without normalization. BatchNorm and/or "Batch Manhattan" (update ∝ sign of the batch gradient) are needed, and BM on top of BN often helps, especially with small training sets. — [Liao et al. 2016](https://arxiv.org/abs/1510.05067)
- **Xiao et al. 2018:** sign-symmetry (B = sign(W)) approaches BP on ImageNet with ResNet-18 and AlexNet, and on MS-COCO with RetinaNet. Akrout et al. quote 37.91% top-1 error for ResNet-18 from this work. — [Xiao, Chen, Liao & Poggio 2018, arXiv:1811.03567](https://arxiv.org/abs/1811.03567); number as cited in [Akrout et al. 2019](https://arxiv.org/abs/1904.05391)
- **Alignment under sign-symmetry:** matrix angles are about 35-80° and δ angles about 30-85° over 100 epochs (ResNet-50, ImageNet). Plain FA stayed above 80° for most layers. — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391) (Fig. 4e-f)
- **Learning rate for sign-symmetry:** Akrout et al. grid-searched it over [0.01, 2.0] for 140 epochs. 0.5 was best, far larger than the BP learning rate, because sign(W) feedback has a very different scale from W. — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391) (App. D.1)
- **Moskovitz et al.:** Batch Manhattan "discard[s] the magnitude"; Adam "can ameliorate this to a degree, but even in this case we found a reduction in performance." Matching feedback norm to forward norm (SN), or scaling by the initial feedback weights, worked better than BM. — [Moskovitz et al. 2018](https://arxiv.org/abs/1812.06488) (Sec. 5.1)

**Optimizer**
- **BioTorch:** Adam beat SGD for FA and DFA in every CIFAR-10 setting (table in Q1). For sign-concordant methods the effect was small or reversed: ResNet-56 uSF SGD 8.2 vs Adam 9.19. Adam also produced smaller B-W angles than SGD on LeNet and ResNet-20 FA. With SGD in DFA, the ratio ||B||/||W|| in the first layers was driven to about 0. — [Sanfiz & Akrout 2021](https://arxiv.org/abs/2108.13446) (Sec. 4.1, Figs. 2-3)

**DFA alignment dynamics**
- **Refinetti et al. 2021:** DFA learning has an "align" phase followed by a "memorise" phase. Alignment proceeds from the bottom layers to the top. Its speed is governed by "the conditioning of the alignment matrices," and data structure explains why DFA fails on CNNs. — [Refinetti, d'Ascoli, Ohana & Goldt, ICML 2021, arXiv:2011.12428](https://arxiv.org/abs/2011.12428)

### Inferences
- **KP decay as a schedule.** Since ||W - B|| ∝ (1-λ)^t, raising λ only for the first N steps (or using a separate, larger feedback-path decay early, then switching to the shared value) should cut early misalignment without the long-run cost Akrout warns about. Per-step λ = 1e-3 for 1000 steps shrinks the initial difference by e^-1. 5e-3 for 500 steps shrinks it by about e^-2.5. The contraction only holds if W and B get the same decay. So the local version is a larger shared decay on both W and B early on, which also regularizes W more strongly during that window. Decaying B alone does not shrink W - B toward zero; it shrinks B toward zero. Whether the extra early regularization of W costs accuracy needs an ablation.
- **Mirror warmup before KP.** One or two passes of noise-driven Hebbian mirroring (η_B ≈ 0.1, λ_WM ≈ 0.5, noise variance matched to λ_WM per Kunin) before the first SGD step could start KP with B already well aligned. This costs extra non-learning passes, so it counts against an equal-per-step-cost comparison. Kunin shows the method is fragile unless input variance ≈ λ_WM, which BN-normalized inputs help with.
- **BN-scale transport.** Akrout copies the BN scale σ into the feedback path. If our no-autograd KP does not apply the BN backward correctly (scale, and the mean/variance terms of the BN Jacobian), that alone could slow early training independent of B-W alignment. Check the BN backward against autograd for one batch.
- **Momentum for B.** Under KP, the updates to B are identical to those for W, so B should get the same momentum buffer treatment as W. A mismatch breaks the exact (1-λ)^t contraction. If our B update uses raw dW while W uses momentum-smoothed updates, B and W drift apart. Check this first; it is cheap and could explain cosines that are lower than the theory predicts.
- **Per-layer learning rates.** Given Moskovitz's gradient-ratio results, scaling each layer's step by ||W_l|| / ||B_l|| early on (or simply normalizing B_l's norm to W_l's, as in SN) is a likely way to make early steps match BP's effective step sizes. Sign-symmetric methods needed a learning rate around 0.5 with SGD, which shows that the feedback scale moves the optimal learning rate a lot.

### Gaps
- No published sweep of KP λ against time-to-accuracy was found.
- No CIFAR VGG study of KP alignment speed was found. A search snippet says a Dual Propagation paper (Høier et al. 2023, [arXiv:2302.01228](https://arxiv.org/abs/2302.01228)) reports that Kolen-Pollack "did not work" for their VGG16 setting. (search snippet only, not verified in full text)
- uSF on BN-before-ReLU VGG: no direct CIFAR-100 numbers found.

## 3. Reports of KP/FA reaching target accuracy in fewer or more steps than backprop

### Takeaway
No source found reports steps or epochs to a target accuracy for KP against BP. The only evidence is learning curves on ImageNet ResNets (Akrout 2019), where the KP and WM test-error curves lie on top of BP's at every epoch. That points to no visible per-epoch delay at ImageNet scale with 2048-sample batches. FA, sign-symmetry and uSF variants converge more slowly than BP per epoch in every curve found.

### Cited Findings
- Akrout et al. Fig. 3 (ResNet-18 and ResNet-50, ImageNet, 100 epochs): the BP, WM and KP test-error curves are nearly indistinguishable throughout training, including the first 10 epochs, where all three fall from 100% to about 60% error. SS lags (about 70-80% error at epoch 10) and FA stays near 100%. Read from the figure; the paper does not tabulate per-epoch values. — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391) (Fig. 3, Fig. 5)
- Moskovitz et al. Fig. 1 (ImageNet): BP reaches lower error faster than FA-uSF Init. and FA-uSF SN at every epoch shown. In the constrained-norm setting (Fig. 4), BP-const is ahead of FA-uSF-const throughout. — [Moskovitz et al. 2018](https://arxiv.org/abs/1812.06488)
- BioTorch ImageNet ResNet-18 validation curves: BP is ahead of uSF, brSF and frSF at every epoch, and FA and DFA plateau at 80-90% error. — [Sanfiz & Akrout 2021](https://arxiv.org/abs/2108.13446) (Table 4 figure)
- A June 2026 preprint on "rank collapse in feedback alignment" reports that FA models "train much more slowly than backpropagation models." The dimensionality of the FA training trajectory stays below about 20 (ending near 12), compared with about 100 for BP. Higher-dimensional updates and normalized representations narrow the gap. — [Overcoming Rank Collapse in Feedback Alignment, arXiv:2606.11123](https://arxiv.org/html/2606.11123.pdf) (search snippet only, not verified in full text)
- Theory: for two-layer overparameterized networks with random backprop weights, the error converges to zero exponentially fast. Alignment between forward and feedback weights appears only with regularization, so convergence does not require alignment. — [Song, Xu & Lafferty, NeurIPS 2021, "Convergence and Alignment of Gradient Descent with Random Backpropagation Weights"](https://proceedings.neurips.cc/paper/2021/file/a576eafbce762079f7d1f77fca1c5cc2-Paper.pdf) (search snippet only)

### Inferences
- **Our setup versus Akrout's.** Their large batch with a 6-epoch linear warmup gives KP plenty of steps at a small learning rate to align before large updates begin. That may be why no delay shows. Our CIFAR setup with batch 128 and no warmup starts large updates while B is still poorly aligned. A short learning-rate warmup (1-5 epochs) is a standard, cheap thing to test, and it should help KP more than BP.
- **What a ~10% delay means.** It equals a few epochs. Akrout's curves are too coarse (100 epochs) to rule out a lag of that size, so our observation does not conflict with theirs.

### Gaps
- No paper reports epochs-to-X% accuracy for KP against BP on CIFAR-10/100.
- No paper reports DFA or KP training faster than BP in steps at equal per-step cost. (The DFA speed claims found are about wall-clock parallelism, not step count.)

## 4. Biological plausibility of each technique

### Takeaway
KP is local in computation but assumes the forward and feedback synapses receive identical learning rates and decay, and that each synapse can read the other pathway's neuron signals through cross-projections. Weight mirroring is local and Hebbian but needs a separate noise-driven offline mode (suggested to correspond to sleep). Sign-concordant initialization or feedback requires signs to correspond, which is weaker than full symmetry but still a form of weight transport. B = W initialization is full symmetry, the very thing these methods try to avoid. Norm matching can be framed as homeostatic synaptic scaling.

### Cited Findings
- **KP:** "the only variables transmitted between cells are the activity vectors y_l and δ_{l+1}, and each synapse computes its own adjustment locally." Kolen and Pollack's original 1994 flow diagram "is not at all biological" because weight changes are computed in one place and sent to both pathways. — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391) (Sec. 5.1-5.2)
- **WM:** the two modes "may correspond to wakefulness and sleep, or simply to practicing a task and then setting it aside." Mirroring needs zero-mean noise, or a baseline firing rate β with "bias-blocking." WM needs no sensory input, so it "could tune feedback paths in sleep or in utero." — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391) (Sec. 4.2, 7; App. C.2)
- **The Akrout implementation itself** passes the BN scale σ into the feedback path, uses BN rather than synaptic scaling, and uses weight-shared convolution. "More brain-like implementations would have to replace BatchNorm with some kind of synaptic scaling, ReLU with a bounded function… and convolution with non-weight-sharing local connections." — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391) (Sec. 6, App. D.3)
- **Kunin et al.** classify the WM and IA primitives (decay, amp, null) as local. SA's "self" primitive (ΔB ∝ Wᵀ) is non-local: it needs "weight estimation," for example via regression discontinuity in spiking neurons (Guerguiev et al. 2019; Lansdell & Kording 2019). — [Kunin et al. 2020](https://arxiv.org/abs/2003.01513) (Sec. 3.1, 5, Fig. 4)
- **Sign constraints:** freezing weight signs early (excitatory/inhibitory, roughly a Dale's-law-style constraint, imposed at 5% of training) badly hurt ImageNet performance: FA-uSF E/I 67.8% top-1 error against 60.1% for FA-uSF Init. Many weight signs were still flipping after 300,000 minibatches. — [Moskovitz et al. 2018](https://arxiv.org/abs/1812.06488) (Table 1, Sec. 5.5)
- **Moskovitz et al.** suggest that "homeostatic mechanisms regulating feedback connections could play a role in normalizing forward and backward synaptic weights" (Turrigiano & Nelson 2004). — [Moskovitz et al. 2018](https://arxiv.org/abs/1812.06488) (Sec. 6)

### Inferences
Plausibility ranking of the speed-ups considered here, our own judgment:

| Technique | Plausibility | Reason |
|---|---|---|
| Larger early KP decay; warmup; per-layer norm control | High | Uses the same local machinery as KP, plus homeostatic scaling |
| Weight-mirror pre-phase | Medium | Local, but needs an offline noise mode |
| Sign-concordant B_0 | Medium-low | Needs developmental sign matching, a weaker form of transport |
| B_0 = W_0 | None | Full transport; use only as an engineering upper bound |

From an engineering or energy point of view (the project goal), B_0 = W_0 or sign-concordant initialization costs nothing at run time. In hardware with separate forward and feedback memories, copying W into B once at initialization is cheap.

### Gaps
- No source found evaluates the plausibility of time-varying (annealed) KP decay.
- Frenkel et al. (DRTP) and Launay et al. (DFA at scale) were not covered in depth because of the search budget. They focus on DFA and fixed-random-feedback variants, which need no feedback learning, rather than on speeding up alignment.
