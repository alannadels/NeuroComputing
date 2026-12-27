# Plain (non-spiking) CNNs with documented backprop and feedback-alignment-family / local-rule results

Scope: standard CNNs for MNIST, Fashion-MNIST (F-MNIST), CIFAR-10, CIFAR-100 and Tiny ImageNet that (a) train well with backprop (BP) and (b) have published numbers under FA, DFA, KP/DKP, sign-symmetry (SS / uSF / brSF / frSF), weight mirrors (WM), DRTP or local losses. Team context: three-factor rule with Kolen-Pollack (KP) learned feedback (direct or layerwise), L1 activity penalty, no autograd backward. Existing team baselines: Conv32-Conv64 (60k params) 79.0% C10 / 51.6% C100; ResNet-18 91.3 / 67.2 (50 epochs, crop+flip).

Notation: all numbers are **test accuracy** unless marked "err" (test error). "Reported" = from the paper's own table/text. "Inference" = my reasoning, kept in the Inferences subsections. Several PDFs were read through text extraction, where some table columns came out misaligned; where I had to work out which value goes in which column, I say so.

## Q1. Standard mid-size plain CNNs: exact specs, params, BP accuracy per dataset

### Takeaway
Only one "normal" mid-size plain CNN has BP results on most of the five datasets plus results without backprop on the same net: Nøkland & Eidnes' **VGG8B** (MNIST 99.74, F-MNIST 95.47, C10 94.01, C100 73.8; about 7-9M params). The small LeNet-style CIFAR nets used in feedback-alignment papers (Biotorch LeNet, Liao, Moskovitz model 1, Nøkland-2016 conv, DRTP, the Bacho & Chu shallow CNN) get only 68-86% on C10 with BP, so most of them are no better than the team's 60k-param net.

### Cited Findings
**VGG8B / VGG11B (Nøkland & Eidnes, ICML 2019, "Training neural networks with local error signals")** — [arXiv 1901.06656](https://arxiv.org/abs/1901.06656)
- VGG8B spec: conv128-conv256-pool-conv256-conv512-pool-conv512-pool-conv512-pool-fc1024-fc. All convs are 3x3, stride 1, pad 1, followed by 2x2 max-pool. BN goes before each nonlinearity and dropout after it (same rate in every layer). ReLU for BP/pred, leaky-ReLU 0.01 for sim/predsim — [arXiv 1901.06656](https://arxiv.org/abs/1901.06656)
- VGG11B spec: conv128-conv128-conv128-conv256-pool-conv256-conv512-pool-conv512-conv512-pool-conv512-pool-fc1024-fc — [arXiv 1901.06656](https://arxiv.org/abs/1901.06656)
- Training: Adam, batch 128. 100 epochs (MNIST, K-MNIST), 200 epochs (F-MNIST, SVHN), 400 epochs (CIFAR, STL). LR multiplied by 0.25 at 50/75/89/94% of training. Single runs; last-epoch error reported — [arXiv 1901.06656](https://arxiv.org/abs/1901.06656)
- Param counts as reported: VGG8B 7.3M (MNIST/F-MNIST/K-MNIST), 8.9M (CIFAR-10, SVHN), 9.0M (CIFAR-100); VGG11B 12M; VGG8B(2x) 28-31M; VGG11B(2x) 42M; VGG11B(3x) 91M — [arXiv 1901.06656](https://arxiv.org/abs/1901.06656)
- BP ("glob") test error: MNIST VGG8B 0.26 (2-px jitter); F-MNIST VGG8B 4.53 (jitter + flip); K-MNIST VGG8B 1.53; CIFAR-10 VGG8B 5.99, VGG11B 5.56, VGG11B(2x) 4.91; CIFAR-100 VGG8B 26.2, VGG11B 25.2, VGG11B(2x) 23.4; SVHN VGG8B 2.29 — [arXiv 1901.06656](https://arxiv.org/abs/1901.06656)

**Biotorch "LeNet" (Sanfiz & Akrout 2021, "Benchmarking the accuracy and robustness of feedback alignment algorithms")** — [arXiv 2108.13446](https://arxiv.org/abs/2108.13446)
- MNIST/F-MNIST LeNet (inputs resized to 32x32): conv5x5x6-maxpool2-conv5x5x16-maxpool2-conv5x5x120-fc84-fc10, ReLU. CIFAR LeNet: conv3x3x32-maxpool2-conv3x3x64-maxpool2-conv3x3x128-fc256-fc10, ReLU. The table shows no BN — [arXiv 2108.13446](https://arxiv.org/abs/2108.13446)
- BP err: MNIST 0.91, F-MNIST 9.20 (SGD, 100 epochs). CIFAR-10 LeNet 14.23 (SGD) / 15.92 (Adam); ResNet-20 8.63 / 10.01; ResNet-56 8.3 / 7.83. CIFAR runs: 250 epochs, batch 128, 5k images held out for validation — [arXiv 2108.13446](https://arxiv.org/abs/2108.13446)

**Liao, Leibo, Poggio (AAAI 2016, "How important is weight symmetry in backpropagation?")** — [arXiv 1510.05067](https://arxiv.org/abs/1510.05067)
- CIFAR-10/100 net: conv5x5x32-maxpool3/2-conv5x5x64-avgpool3/2-conv5x5x64-avgpool3/2-fc128-fc10/100, ReLU. MNIST net: conv5x5x20-maxpool-conv5x5x50-maxpool-fc500-fc10 — [arXiv 1510.05067](https://arxiv.org/abs/1510.05067)
- BP err (SGD / SGD+BN): MNIST 0.67 / 0.52; CIFAR-10 22.73 / 16.75; CIFAR-100 55.15 / 49.44. Best validation error over 5 runs — [arXiv 1510.05067](https://arxiv.org/abs/1510.05067)

**Moskovitz, Litwin-Kumar, Abbott (2018, "Feedback alignment in deep convolutional networks")** — [arXiv 1812.06488](https://arxiv.org/abs/1812.06488)
- Two CIFAR-10 models: a LeNet-style model ("Model 1", 154 epochs) and a 9-conv-layer All-CNN after Springenberg et al. ("Model 2", 256 epochs, dropout 0.2 on input and 0.5 after downsampling layers). The ImageNet models are scaled-up versions of these two. Optimizer: Adam — [arXiv 1812.06488](https://arxiv.org/abs/1812.06488)
- BP top-1 err: MNIST 0.8; CIFAR-10 Model 1 17.2, Model 2 (All-CNN) 11.0; ImageNet Model 1 79.5, Model 2 45.5 — [arXiv 1812.06488](https://arxiv.org/abs/1812.06488)

**Nøkland 2016 (DFA, NeurIPS)** — [arXiv 1609.01596](https://arxiv.org/abs/1609.01596)
- The conv net is "identical to the one used in the dropout paper (Srivastava et al.)" but with tanh. BP err CIFAR-10 22.5±0.4, CIFAR-100 51.7±0.2 — [ar5iv 1609.01596](https://ar5iv.labs.arxiv.org/html/1609.01596)

**Bacho & Chu (Neural Networks 2023, "Low-variance forward gradients using DFA and momentum")** — [arXiv 2212.07282](https://arxiv.org/abs/2212.07282)
- Shallow CNN 15C5-P2-40C5-P2-128-10. BP: MNIST 99.32, F-MNIST 92.10, CIFAR-10 68.11 (Adam 1e-4, 100 epochs, no augmentation) — [arXiv 2212.07282](https://arxiv.org/abs/2212.07282)
- AlexNet with BN after each conv and dropout removed. BP: CIFAR-100 60.43, Tiny ImageNet 40.55 (no augmentation, 10 runs) — [arXiv 2212.07282](https://arxiv.org/abs/2212.07282)

**Bartunov et al. (NeurIPS 2018, "Assessing the scalability of biologically-motivated deep learning algorithms")** — [arXiv 1807.04587](https://arxiv.org/abs/1807.04587)
- BP conv net on CIFAR-10: 41.32 test err for the fully connected net, 32.41 for the conv net (Table 1, "BP CONVNET"). This is a weak baseline, used to compare against locally connected nets — [arXiv 1807.04587](https://arxiv.org/abs/1807.04587)

**Boeshertz, Pascanu, Clopath (2026, "Overcoming rank collapse in feedback alignment")** — [arXiv 2606.11123](https://arxiv.org/abs/2606.11123)
- BP AlexNet / ResNet-18, 90 epochs, cosine LR, 2 seeds. With BN: STL-10 79.6 / 77.2, CIFAR-100 71.9 / 76.8, Tiny ImageNet 56.7 / 50.0. Without BN: CIFAR-100 69.9 / 71.9, Tiny ImageNet 52.6 / 40.0 — [arXiv 2606.11123](https://arxiv.org/abs/2606.11123)

**ResNet-20 for reference** — BP 91.64% CIFAR-10 (SGD, 200 epochs, 5 seeds) — [Li & Benna 2024, arXiv 2405.20594](https://arxiv.org/abs/2405.20594)

### Inferences
- The VGG8B numbers come from 400 epochs of Adam with dropout tuned per dataset. At the team's 50-100 epochs, BP VGG8B will probably land around 92-93.5% on C10 and 70-73% on C100. That is my estimate from typical VGG convergence curves, not a reported number.
- The All-CNN BP baseline in Moskovitz is 89.0%, below the 92.75% reported in the original All-CNN paper (Springenberg 2014, not fetched here). The 9-layer All-CNN is a reasonable mid-size option, but its feedback-alignment results only cover FA/uSF.
- Small LeNet-style nets (32-64-128 channels, no BN) top out at 77-86% C10 with BP, so they are roughly at the level of the team's current 60k net. They do not fill the gap "between 79% and ResNet-18".

### Gaps
- None of these papers report param counts for the Biotorch LeNet or Moskovitz models. The pages that would give VGG8B's numbers on Tiny ImageNet and STL-10 were not fetched (Nøkland reports STL-10 but not Tiny ImageNet).
- I did not find a Network-in-Network or VGG-11 (the original ImageNet VGG adapted to CIFAR) paper that reports FA/KP results.

## Q2. Reported accuracy under FA, DFA, KP, SS, WM, DRTP and local losses; gap to BP and how it changes with depth, width, BN and pooling

### Takeaway
With learned or sign-matched feedback (KP, WM, sign-symmetry) and BN, the gap to BP is small: about 0-1 pt for layerwise KP/WM on ResNet ImageNet, and about 1-3 pts for SS on CIFAR ResNets. Fixed random feedback (FA/DFA) on conv nets has a large gap: 5-9 pts on shallow nets, 20-30 pts on ResNet-20/56 C10, and near-chance on ImageNet ResNets. Direct KP (DKP) falls in between, about 8-15 pts behind BP. Local-loss training (predsim) on VGG8B matches or beats BP. The backprop-free variant (predsim-bpf, using FA/random projection) is about 3 pts behind on C10.

### Cited Findings
**Local losses / FA-based local learning on VGG8B (Nøkland & Eidnes 2019)** — [arXiv 1901.06656](https://arxiv.org/abs/1901.06656)
- predsim (local losses, each layer detached; the local auxiliary loss still uses BP within the layer) err: MNIST 0.31, F-MNIST 4.65, K-MNIST 1.36, CIFAR-10 5.58, CIFAR-100 24.1, SVHN 1.74 for VGG8B. BP ("glob") err for comparison: 0.26, 4.53, 1.53, 5.99, 26.2, 2.29 — [arXiv 1901.06656](https://arxiv.org/abs/1901.06656)
- Wider/deeper: VGG11B(2x) predsim C10 4.42 vs BP 4.91; C100 21.2 vs BP 23.4. VGG11B(3x)+cutout C10 3.60 — [arXiv 1901.06656](https://arxiv.org/abs/1901.06656)
- Fully backprop-free variants on CIFAR-10. "pred-bpf" uses feedback alignment to carry the local classifier's error into the layer; "sim-bpf" uses a random target projection of size 128. Err: VGG8B pred-bpf 9.80, sim-bpf 13.39, predsim-bpf 9.02 (90.98% acc); VGG8B(2x) predsim-bpf 7.80 (92.2% acc) — [arXiv 1901.06656](https://arxiv.org/abs/1901.06656)
- Per the paper, the previous best CIFAR-10 result without backprop was 16.9% err (DenseFA, Moskovitz), or 12.6% err if sign-concordant feedback counts as backprop-free — [arXiv 1901.06656](https://arxiv.org/abs/1901.06656)

**Biotorch benchmark (Sanfiz & Akrout 2021)**, err — [arXiv 2108.13446](https://arxiv.org/abs/2108.13446)
- LeNet MNIST: BP 0.91, FA 1.7, DFA 1.61, uSF 0.94, brSF 0.91, frSF 0.97. F-MNIST: BP 9.20, FA 13.06, DFA 12.81, uSF 9.69, brSF 10.02, frSF 9.61 — [arXiv 2108.13446](https://arxiv.org/abs/2108.13446)
- CIFAR-10 (SGD / Adam). LeNet: BP 14.23/15.92, FA 46.69/40.67, DFA 54.21/37.59, uSF 16.22/16.34, brSF 16.02/17.08, frSF 16.86/16.83. ResNet-20: BP 8.63/10.01, FA 32.16/29.59, DFA 45.94/32.16, uSF 10.05/10.59. ResNet-56: BP 8.3/7.83, FA 34.88/29.23, DFA 38.01/32.02, uSF 8.2/9.19 — [arXiv 2108.13446](https://arxiv.org/abs/2108.13446)
- ImageNet ResNet-18 top-1 err: BP 30.39, FA 85.25, DFA 82.45, uSF 34.97, brSF 37.21, frSF 36.5 — [arXiv 2108.13446](https://arxiv.org/abs/2108.13446)
- Biotorch does not include KP or weight mirrors (methods: FA, DFA, uSF, brSF, frSF) — [arXiv 2108.13446](https://arxiv.org/abs/2108.13446)

**Akrout et al. (NeurIPS 2019, "Deep learning without weight transport"): KP and weight mirrors** — [arXiv 1904.05391](https://arxiv.org/abs/1904.05391)
- ImageNet ResNet-18 top-1 err: BP 30.1, KP 29.2, WM 30.2, SS 39.2, FA 97.4. ResNet-50: BP 22.9, WM 23.4, KP 23.9, SS 33.8, FA 98.9 — [arXiv 1904.05391](https://arxiv.org/abs/1904.05391)
- With BN placed before ReLU, SS improved to 37.8 (ResNet-18) and 32.6 (ResNet-50). The same change made little difference for BP, FA, KP and WM — [arXiv 1904.05391](https://arxiv.org/abs/1904.05391)
- KP needs matched learning rates and weight decay in the forward and feedback paths. Weight decay is what makes the forward and feedback weights converge to each other — [arXiv 1904.05391](https://arxiv.org/abs/1904.05391)
- Akrout et al. report no CIFAR or small-CNN results.

**Moskovitz et al. 2018**, top-1 err — [arXiv 1812.06488](https://arxiv.org/abs/1812.06488)
- BP: MNIST 0.8, C10-Model1 17.2, C10-AllCNN 11.0, ImageNet-1 79.5, ImageNet-2 45.5. Plain FA: 1.1, 26.6, 35.6, 95.2, 94.5. DFA: C10-Model1 28.6. DenseFA: C10-Model1 16.9. The best sign-concordant (uSF) variant with their initialization/normalization reaches 12.6 on the All-CNN, close to BP's 11.0 — [arXiv 1812.06488](https://arxiv.org/abs/1812.06488). Caveat: in the extracted PDF the uSF row labels are scrambled. The 16.9 (DenseFA) and 12.6 (sign-concordant) values are confirmed by Nøkland & Eidnes' description of this paper ([arXiv 1901.06656](https://arxiv.org/abs/1901.06656)).

**Liao, Leibo, Poggio 2016**, err — [arXiv 1510.05067](https://arxiv.org/abs/1510.05067)
- uSF+BN: MNIST 0.55, CIFAR-10 19.48, CIFAR-100 57.19. uSF+BN+Batch-Manhattan: 0.83 / 19.29 / 53.12. BP (SGD+BN): 0.52 / 16.75 / 49.44 (values confirmed in Table 5) — [arXiv 1510.05067](https://arxiv.org/abs/1510.05067)
- Plain uSF without normalization diverged: 90% err on CIFAR-10, 99% on CIFAR-100. The authors conclude that BN or Batch Manhattan is "necessary for these asymmetric backpropagation algorithms to work". Fixed random feedback (FA) performs poorly unless combined with BN — [arXiv 1510.05067](https://arxiv.org/abs/1510.05067)

**Nøkland 2016 DFA**, err — [ar5iv 1609.01596](https://ar5iv.labs.arxiv.org/html/1609.01596)
- CONV tanh. CIFAR-10: BP 22.5, FA 27.1, DFA 26.9. CIFAR-100: BP 51.7, FA 60.5, DFA 59.0 — [ar5iv 1609.01596](https://ar5iv.labs.arxiv.org/html/1609.01596)

**Bacho & Chu 2023: DFA and Direct KP (DKP)**, accuracy — [arXiv 2212.07282](https://arxiv.org/abs/2212.07282)
- Shallow CNN (15C5-P2-40C5-P2-128). MNIST: BP 99.32, DFA 98.80, DKP 99.08. F-MNIST: BP 92.10, DFA 89.69, DKP 90.39. CIFAR-10: BP 68.11, DFA 58.14, DKP 60.30. (Their method, FDFA: 99.16 / 91.54 / 66.96.) — [arXiv 2212.07282](https://arxiv.org/abs/2212.07282)
- AlexNet+BN. CIFAR-100: BP 60.43, DFA 35.75, DKP 49.15. Tiny ImageNet: BP 40.55, DFA 17.47, DKP 25.36 (FDFA 57.27 / 36.47) — [arXiv 2212.07282](https://arxiv.org/abs/2212.07282). Caveat: the PDF table rows came out shifted in extraction. My assignment of values to methods matches the authors' text ("FDFA improves by at least 10% the performance of DKP on Tiny ImageNet"; one method "unable to converge ... 3.43% and 0.70%") and the search-engine snippet that gives DFA 17.47 and DKP 25.36.
- They removed dropout from AlexNet "as we found that it negatively affects feedback learning" and added BN after each conv "to help training" — [arXiv 2212.07282](https://arxiv.org/abs/2212.07282)

**Webster, Choi, Ahn (2021): original DKP paper**
- Proposes learning the DFA feedback matrices with Kolen-Pollack, to improve DFA on deep CNNs — [Papers with Code entry](https://astro.paperswithcode.com/paper/learning-the-connections-in-direct-feedback) (the page now redirects; its contents come only from a search-engine summary). The leaderboard summary lists CIFAR-100 AlexNet KP 66.78, DFA 48.03, FA 19.49. **Not verified against the paper's tables**, and the BP baseline is unknown.

**Li & Benna 2024 (Product Feedback Alignment)** — [arXiv 2405.20594](https://arxiv.org/abs/2405.20594)
- ResNet-20 CIFAR-10 BP 91.64%. PFA and SF are described as "comparable to BP" and FA/DFA as significantly lower (numbers appear only in figures). ImageNet ResNet-18: BP 69.69, PFA 68.46, PFA-o 69.30, SF 64.63 — [arXiv 2405.20594](https://arxiv.org/abs/2405.20594)
- They state that KP and WM reach BP-level performance but converge to nearly exact weight symmetry — [arXiv 2405.20594](https://arxiv.org/abs/2405.20594)

**Boeshertz et al. 2026: FA with BN and the Muon optimizer**, accuracy — [arXiv 2606.11123](https://arxiv.org/abs/2606.11123)
- FA baseline / +BN / +Muon+BN. AlexNet: CIFAR-100 9.9 / 31.6 / 38.1; Tiny ImageNet 6.4 / 28.1 / 32.1; STL-10 34.2 / 60.5 / 67.5. ResNet-18: CIFAR-100 1.4 / 37.1 / 46.1; Tiny ImageNet 0.7 / 21.6 / 24.3. The comparable BP numbers (with BN) are 71.9 / 56.7 (AlexNet) and 76.8 / 50.0 (ResNet-18) — [arXiv 2606.11123](https://arxiv.org/abs/2606.11123)
- In 1-4-layer CNNs (64 channels, 3x3 conv, 2x2 max-pool) on CIFAR-10, FA accuracy falls as depth grows. With 4 conv layers: AdamW FA 59.5%, Muon FA 69.5% — [arXiv 2606.11123](https://arxiv.org/abs/2606.11123)

**Bartunov et al. 2018** — [arXiv 1807.04587](https://arxiv.org/abs/1807.04587)
- CIFAR-10, locally connected (no weight sharing) err: FA 40.21, DFA 37.44, BP 44.41; BP conv net 32.41. On ImageNet, FA top-1 err was 93.08. DFA could not be run on large nets because of memory limits — [arXiv 1807.04587](https://arxiv.org/abs/1807.04587)

**DRTP (Frenkel, Lefebvre, Bol 2021, Frontiers in Neuroscience)** — [arXiv 1909.01311](https://arxiv.org/abs/1909.01311)
- Small CONV nets (CIFAR-10: two conv layers, two fc1000 tanh layers). The authors report that when kernels are trained, "only BP is able to provide a significant advantage". FA gives only a slight improvement, and DFA and DRTP are negatively affected, which they attribute to a convolutional "bottleneck effect". (The numeric table did not extract.) — [arXiv 1909.01311](https://arxiv.org/abs/1909.01311)

### Inferences
- Size of the gap, by family (on CIFAR-scale conv nets with BN):
  - Layerwise KP/WM: about 0-1 pt in the only CNN evidence, which is ImageNet ResNets.
  - Sign-symmetry: about 1-3 pts on CIFAR, 5-9 pts on ImageNet.
  - Direct KP: about 2-3 pts on MNIST/F-MNIST, about 8 pts on a weak C10 CNN, about 11-15 pts on AlexNet C100 / Tiny ImageNet.
  - DFA: 4-10 pts on shallow nets, 20-30 pts on ResNets.
  - FA: 5-9 pts on shallow nets; near-chance on deep nets unless BN (and an optimizer like Adam/Muon) is used.
- The team's rule is KP-based. With the **layerwise** path it belongs to the family that is close to BP. With the **direct** path it should be expected to behave like DKP, which degrades with depth and dataset difficulty.
- No paper I found reports **layerwise KP on a plain VGG-style CNN on CIFAR**. A VGG-8-class KP result from the team would therefore be new rather than a replication. The closest comparison points are Akrout (ResNets on ImageNet) and Nøkland's predsim-bpf (VGG8B, C10 91.0%).

### Gaps
- No verified KP/WM numbers on CIFAR-10/100 plain CNNs. The Webster DKP leaderboard numbers are unverified.
- The DRTP CIFAR-10 numeric table could not be extracted.
- I found no source that varies pooling type (max vs. average vs. strided conv) under FA/KP while holding everything else fixed.

## Q3. Architectural features that hurt or help FA/DFA/KP on convolutions

### Takeaway
What hurts: conv layers with few channels (too little flexibility to align with fixed random feedback), depth, missing normalization, dropout (for learned feedback), and initialization that doesn't match the feedback scaling. What helps: BN (consistently, sometimes by 20-35 pts), wider layers, adaptive or orthogonalized optimizers (Adam, Muon), sign-concordant or learned (KP/WM) feedback, and weight decay matched across the two paths (KP). There is no clean evidence on max-pool vs. average-pool.

### Cited Findings
- **Weight sharing and narrow conv layers block alignment.** A conv layer is a block-Toeplitz matrix with repeated, mostly-zero structure, so the weight-alignment condition "is impossible for a general choice of F_l". This "confirms ... that CNNs don't have enough flexibility to align (Launay et al., 2019)" — [Refinetti et al., ICML 2021, arXiv 2011.12428](https://arxiv.org/abs/2011.12428)
- **Bottleneck effect.** In small conv nets, FA/DFA give no significant gain over fixed random kernels, because there is "not enough parameter redundancy in convolutional layers". The angle to the BP gradient stays at about 90 degrees — [Frenkel et al., arXiv 1909.01311](https://arxiv.org/abs/1909.01311)
- **Width helps; depth hurts.** "Using more channels leads to a decrease of the gap between FA and BP [Boopathy and Fiete, 2022]; however, in sufficiently deep networks, this gap remains large". FA accuracy decreases with depth (1 to 4 conv layers). The paper links this to the FA error signal having much lower rank, which they call rank collapse — [Boeshertz et al., arXiv 2606.11123](https://arxiv.org/abs/2606.11123)
- **BN helps.** For FA, adding BN raised AlexNet CIFAR-100 from 9.9 to 31.6 and ResNet-18 CIFAR-100 from 1.4 to 37.1 — [arXiv 2606.11123](https://arxiv.org/abs/2606.11123). Liao et al. conclude that BN or Batch Manhattan is "necessary" for asymmetric BP, and that random feedback works much better with BN — [arXiv 1510.05067](https://arxiv.org/abs/1510.05067). BN placed before ReLU helps sign-symmetry but makes little difference for KP/WM — [arXiv 1904.05391](https://arxiv.org/abs/1904.05391)
- **Depth hurts fixed-random feedback, but not sign-concordant feedback.** Biotorch CIFAR-10 FA err goes from about 40.7 (LeNet, Adam) to 29.6 (ResNet-20) to 29.2 (ResNet-56). The gap to BP grows from about 25 pts to about 21 pts, while BP improves much more. uSF stays within about 1-2 pts of BP at every depth. Mismatched initialization "compounds with network depth" — [arXiv 2108.13446](https://arxiv.org/abs/2108.13446)
- **Optimizer.** "Adam outperformed SGD in all the network configurations for the FA and DFA methods" — [arXiv 2108.13446](https://arxiv.org/abs/2108.13446). Muon (orthogonalized updates) stops FA accuracy from falling with depth — [arXiv 2606.11123](https://arxiv.org/abs/2606.11123)
- **Initialization and normalization of the feedback scale** were needed for deep FA (Moskovitz: their "Init." and "SN" variants, plus norm-constrained weights) — [arXiv 1812.06488](https://arxiv.org/abs/1812.06488)
- **Dropout hurts learned feedback.** Bacho & Chu removed AlexNet's dropout because it "negatively affects feedback learning" — [arXiv 2212.07282](https://arxiv.org/abs/2212.07282). In DRTP, dropout had no positive effect on conv nets — [arXiv 1909.01311](https://arxiv.org/abs/1909.01311)
- **DFA on CNNs.** DFA "is unable to train deep convolution layers", though it scales to Transformers (Launay 2020, as cited in) — [arXiv 2212.07282](https://arxiv.org/abs/2212.07282). DFA on ImageNet ResNet-18 reaches 82.45 err — [arXiv 2108.13446](https://arxiv.org/abs/2108.13446)
- **Pooling.** In Nøkland 2016 the DFA error was injected after the max-pool layers — [ar5iv 1609.01596](https://ar5iv.labs.arxiv.org/html/1609.01596). Nøkland & Eidnes' VGG8B, which trains well with local and FA-based losses, uses 2x2 max-pool throughout — [arXiv 1901.06656](https://arxiv.org/abs/1901.06656)

### Inferences
- For the team's three-factor KP rule, max-pool is probably harmless. The backward pass through max-pool is just a routing mask that can be computed locally from the forward argmax. Average-pool is equally local. I found no evidence either way on accuracy.
- Bottleneck layers (1x1 reductions, as in ResNet-50 or NiN) and very narrow early layers (Conv32) are the riskiest choices for fixed-feedback or direct paths. With layerwise KP they should matter less, because KP drives B toward W^T.
- BN creates an implementation problem under "no autograd backward": the BN backward includes batch-statistic terms. The team would need either a hand-written local BN backward or to treat BN as a fixed affine transform during the update. None of the cited papers discuss this, so it is a design decision for the team.
- With an L1 activity penalty, ReLU nets may end up with many silent units. Since the local derivative term of the three-factor rule is zero for those units, they stop learning. Wider layers would buffer against this. This is reasoning only; no source tests it.

### Gaps
- No source runs a controlled max-pool vs. avg-pool vs. strided-conv comparison under FA/KP.
- No source studies how an L1 activity/energy penalty interacts with KP or FA in CNNs.
- Boopathy & Fiete 2022 (the width result) is cited secondhand via Boeshertz et al. and was not fetched.

## Q4. Tiny ImageNet (64x64, 200 classes): small-CNN BP accuracy and FA/KP results

### Takeaway
Small or mid-size CNNs trained from scratch with BP reach about 40-57% top-1 on Tiny ImageNet in the papers that also report feedback-alignment results. Under fixed or direct feedback the best reported numbers are about 24-32% (FA with BN + Muon) and about 25% (DKP on AlexNet). I found no layerwise KP or WM results on Tiny ImageNet.

### Cited Findings
- AlexNet+BN, 100 epochs, Adam, no augmentation: BP 40.55, DFA 17.47, DKP 25.36, FDFA 36.47 — [Bacho & Chu, arXiv 2212.07282](https://arxiv.org/abs/2212.07282)
- AlexNet, 90 epochs, cosine LR, batch 256: BP 52.6 (no BN) / 56.7 (BN). FA 6.4 (baseline) / 28.1 (BN) / 32.1 (BN+Muon). ResNet-18: BP 40.0 / 50.0; FA 0.7 / 21.6 / 24.3 — [Boeshertz et al., arXiv 2606.11123](https://arxiv.org/abs/2606.11123)
- Webster et al. (DKP) list Tiny ImageNet among their benchmarks according to secondary descriptions, but I could not retrieve their numbers — [Papers with Code entry](https://astro.paperswithcode.com/paper/learning-the-connections-in-direct-feedback)

### Inferences
- A VGG8B-style net with 4 pooling stages turns a 64x64 input into a 4x4x512 map. Adding a 5th pool, or global average pooling, keeps the FC head small. I would expect BP accuracy in the mid-50s at 50-100 epochs with crop+flip, by analogy with the AlexNet+BN 56.7. This is not a reported number.
- Given the DKP gap of about 15 pts on AlexNet, a direct-path KP rule will probably land around 25-40% on Tiny ImageNet. A layerwise KP path should land closer to BP, but there is no data on this.

### Gaps
- No layerwise KP, weight-mirror or sign-symmetry results on Tiny ImageNet with plain CNNs.
- No VGG8B / VGG11B BP numbers on Tiny ImageNet from the Nøkland line of work.

## Q5. Recommendation: two candidate architectures (small, medium) with expected BP accuracy and expected KP gap

### Takeaway
**Medium: VGG8B (Nøkland & Eidnes 2019), as published (BN, max-pool, ReLU).** It is a standard VGG-style net, not designed for local learning. It reaches about 94% C10 / 74% C100 with BP, and it has documented results without backprop on the same net (predsim-bpf 91.0% C10). **Small: the same family at half width ("VGG8B-0.5x": 64-128-128-256-256-256, fc512),** which gives a clean width ablation and fits the "between 79% and 91%" target. As a second small option with direct literature support, use the **Biotorch CIFAR-LeNet with BN added** (C10 BP about 84-86%; FA, DFA and SS numbers published).

### Cited Findings (basis for the expected numbers)
- VGG8B BP err: MNIST 0.26, F-MNIST 4.53, C10 5.99, C100 26.2. Without backprop (predsim-bpf, FA/random projection): C10 9.02 err; 2x width 7.80 err — [arXiv 1901.06656](https://arxiv.org/abs/1901.06656)
- Biotorch LeNet C10 BP err 14.23 (SGD); uSF 16.22-16.34; FA/DFA 37.6-54.2 — [arXiv 2108.13446](https://arxiv.org/abs/2108.13446)
- Layerwise KP matched or slightly beat BP on ImageNet ResNet-18 (29.2 vs 30.1 err) — [arXiv 1904.05391](https://arxiv.org/abs/1904.05391)
- DKP vs BP: shallow CNN C10 60.30 vs 68.11; AlexNet C100 49.15 vs 60.43; Tiny ImageNet 25.36 vs 40.55 — [arXiv 2212.07282](https://arxiv.org/abs/2212.07282)
- Wider conv layers shrink the FA-BP gap; BN is needed for asymmetric feedback — [arXiv 2606.11123](https://arxiv.org/abs/2606.11123); [arXiv 1510.05067](https://arxiv.org/abs/1510.05067)

### Inferences (all numbers below are my estimates, not reported results)
**Candidate M — VGG8B (Nøkland & Eidnes spec, about 7-9M params):**
conv3x3-128 > conv256 > MP > conv256 > conv512 > MP > conv512 > MP > conv512 > MP > fc1024 > fc(classes). BN before ReLU. Light or no dropout (dropout hurts learned feedback). For Tiny ImageNet add one more MP or use GAP before fc1024.

| Dataset | Expected BP (50-100 ep, crop+flip, 5 seeds) | Expected layerwise-KP gap | Expected direct-KP gap |
|---|---|---|---|
| MNIST | 99.6-99.7 | <0.2 pt | 0.2-0.5 pt |
| F-MNIST | 94.5-95.3 | 0.5-1.5 pt | 1.5-3 pt |
| CIFAR-10 | 92-93.5 | 1-3 pt | 5-10 pt |
| CIFAR-100 | 70-73 | 2-5 pt | 10-15 pt |
| Tiny ImageNet | 50-56 | 3-7 pt | 12-20 pt |

Why: KP's ImageNet-ResNet parity is the best evidence for the layerwise path, and it should transfer more easily to a plain BN-VGG than to a residual net. The direct-path gaps are scaled from the DKP gaps (8 pts on a weak C10 CNN, 11 pts on AlexNet C100, 15 pts on Tiny ImageNet). predsim-bpf at 91% C10 on this exact net shows that a backprop-free signal can train it well. Cost: about 0.3-0.4 GFLOPs per 32x32 image. 100 epochs on a single consumer GPU should take roughly 1-2 h per run, so 5 seeds x 5 datasets x 2 rules is feasible but substantial (about 50-100 GPU-hours).

**Candidate S — VGG8B at half width (about 2M params), or Biotorch-LeNet+BN (fewer than 1M params):**
- VGG8B-0.5x expected BP: C10 about 89-91, C100 about 63-67, F-MNIST about 94.5, MNIST about 99.6, Tiny ImageNet about 42-48. Gaps should be somewhat larger than for the full-width net, because narrower conv layers align less well, especially on the direct path.
- Biotorch-LeNet+BN expected BP: C10 about 84-86, C100 about 55-60. Its advantage is that FA, DFA and SS have been published on the same net (without BN), so the team's KP rule can be placed directly on Biotorch's scale. Expected layerwise-KP gap about 1-3 pts on C10, judging from uSF's 2 pts on this net.

Implementation notes for the team's no-autograd three-factor rule:
1. Give BN a hand-written local backward, or freeze its statistics during the update.
2. Max-pool backward is just a stored argmax mask, which is local.
3. Use the same weight decay on W and B for KP (Akrout).
4. Use Adam for both paths (Biotorch, Bacho & Chu).
5. Avoid 1x1 bottlenecks and very narrow first layers.
6. Report the ResNet-18 KP run as an upper reference, since Akrout shows KP works on residual nets.

### Gaps
- None of the expected numbers above are measured. No paper reports layerwise KP on VGG8B or on a half-width VGG.
- I did not verify a param count for the half-width VGG8B variant. About 2M is my estimate from scaling channels by 0.5, which cuts conv params by roughly 4x.
- The best existing evidence on how an L1 energy penalty interacts with KP comes from spiking/neuromorphic work, which is outside this scope.
