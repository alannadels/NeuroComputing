# Scaling feedback alignment, Kolen-Pollack and related local rules past 2-3 hidden layers, especially in spiking networks

Scope note: covered through early November 2026. Items under "Cited Findings" are numbers or claims taken from the linked paper. Items under "Inferences" are my reasoning, including anything specific to the team's code. Accuracy is test accuracy unless stated. "Spiking" means the forward network that was trained is spiking.

## What are the documented failure modes with depth?

### Takeaway
Depth failure is not one problem. At least six mechanisms are documented: lower-layer misalignment, a magnitude mismatch that grows as a product over layers, narrow or convolutional layers that cannot align, low-rank error signals, runaway activation scale, and sequential alignment that sacrifices lower layers. Kolen-Pollack (KP) fixes the alignment term at ImageNet scale in rate networks, but no reviewed source shows it doing so in deep LIF networks.

### Cited Findings

**Alignment angle decay**
- Non-spiking ImageNet: feedback alignment (FA) stayed above 80° for most layers in ResNet-18/50, while KP's matrix and δ angles were near zero within 20 epochs and held there. Weight mirrors stayed under 12° for matrix angles and under 25° for δ angles, with larger δ errors in earlier layers — [Akrout et al., NeurIPS 2019](https://arxiv.org/abs/1904.05391)
- Top-1 error, same paper: ResNet-18 BP 30.1, FA 97.4, sign-symmetry 37.8-39.2, weight mirror 30.2, KP 29.2. ResNet-50 BP 22.9, FA 98.9, sign-symmetry 32.6-33.8, weight mirror 23.4, KP 23.9 — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391)
- Plain FA aligns top layers with the BP gradient but not lower ones — [Moskovitz et al. 2018](https://arxiv.org/abs/1812.06488)
- Per-layer cosine on pre-LayerNorm ResMLPs on CIFAR-10 (d=512, L in {2,4,6,8,12}, seed 42): FA's mean deep-block BP cosine falls from +0.96 at L=2 to +0.09 at L=12, while BP holds at +0.94 or above. FA's layer-0 cosine is near zero (about +0.05). DFA has the inverse profile: layer-0 cosine +0.38 to +0.40, deep blocks about 0 — [Hao et al., June 2026 preprint](https://arxiv.org/abs/2606.21126)
- Accuracy plus aggregate cosine can both look fine while the network has not learned. At d=512, L=2, FA reached 0.345 and DFA 0.297, against 0.349 for a baseline whose residual blocks were never trained and 0.607 for BP — [Hao et al. 2026](https://arxiv.org/abs/2606.21126)
- Scale of failure at ImageNet: FA 93.08% top-1 error versus BP 71.43% (locally connected), and no tested FA or target-propagation variant scaled — [Bartunov et al., NeurIPS 2018](https://arxiv.org/abs/1807.04587)

**Feedback magnitude mismatch and vanishing signal**
- The BP-to-FA gradient ratio is a product over layers, so it grows or shrinks exponentially with depth. Fixed feedback norms with changing forward norms make it worse. Forward weight distributions drift even with careful initialization — [Moskovitz et al. 2018](https://arxiv.org/abs/1812.06488)
- Some asymmetric feedback schemes cause exploding or vanishing gradients that stop learning — [Liao, Leibo and Poggio, AAAI 2016](https://arxiv.org/abs/1510.05067)
- Predictive coding has error signals that decay exponentially with depth, which leaves vanishing updates in early layers. Direct KP is one fix for that specific decay — [DKP-PC, 2026 preprint](https://arxiv.org/abs/2602.15571)

**Narrow and convolutional bottlenecks**
- Narrow layers lack the degrees of freedom to both learn and align. In a 3x800 CIFAR-10 network, accuracy and alignment rose as more neurons in layer 2 could align, plateauing around 100 neurons. Layer alignment (cosine) for a convolutional network was conv1 0.02, conv2 0.15, conv3 0.59, classifier 1.00. VGG-16 DFA reached 1% on CIFAR-100 versus 60% for BP — [Launay et al. 2019](https://arxiv.org/abs/1906.04554). The bottleneck explanation is stated there as a hypothesis.
- DFA does work on non-convolutional modern architectures such as graph convolutions and attention, with performance close to BP — [Launay et al., NeurIPS 2020](https://arxiv.org/abs/2006.12878)
- Conditioning of the alignment matrices is another proposed cause of DFA's convolutional failure. Correlated or unequal-variance error components reduce alignment — [Refinetti et al., ICML 2021](https://arxiv.org/abs/2011.12428)

**Low-rank error signal (newest explanation)**
- The FA error has considerably lower effective rank than BP, which limits parameter-space exploration. The authors call poor FA in deep CNNs a dimensionality problem and not only an alignment problem — [Boeshertz, Pascanu and Clopath, June 2026 preprint, listed as a NeurIPS 2026 poster](https://arxiv.org/abs/2606.11123)

**Sequential alignment that sacrifices lower layers**
- Align-then-memorise runs from bottom to top. In a 4-weight-layer ReLU network on CIFAR-10 with 10% shuffled labels, layer 2 peaked in weight alignment around epoch 1000, layer 3 around epoch 2000, and the last layer kept rising. The authors argue that keeping top-layer alignment high matters most, since it affects the gradient alignment of all layers below — [Refinetti et al. 2021](https://arxiv.org/abs/2011.12428)

**Activation scale runaway (the rate-collapse analogue)**
- With no skip connection, DFA's final hidden norm rose from 4.69 to 2.2 × 10^4 in three epochs, and BP's reference gradient fell to the numerical floor. A per-block scale penalty fixed this mode but not the credit-quality mode, and the authors describe the two as causally independent — [Hao et al. 2026](https://arxiv.org/abs/2606.21126)

**Dead and saturated units**
- SNN work names both dead and constantly bursting neurons as failure modes that remove units from the representation. Soft regularization is the standard fix — [Spiking autoencoder study, 2021](https://arxiv.org/abs/2109.11045)
- DFA performance is sensitive to activation choice. On 3x800 CIFAR-10: ReLU 40.24%, LeakyReLU(0.01) 37.88%, |x| 50.21%, LeakyReLU(-0.5) 52.94%, baseline 46.46% — [Launay et al. 2019](https://arxiv.org/abs/1906.04554)
- Spiking-specific statement: DFA suffered roughly a 16% accuracy drop versus BP on CIFAR-10 in a five-layer model. This is cited in TESS from an earlier paper, and I did not check the original — [TESS, 2025](https://arxiv.org/abs/2502.01837)

**A counter-example worth keeping**
- DFA alone trained a 100-hidden-layer MNIST network, and conv CIFAR-10 errors were BP 22.5, FA 27.1, DFA 26.9 — [Nøkland, NeurIPS 2016](https://arxiv.org/abs/1609.01596). So depth alone is not the barrier on easy tasks.

### Inferences
- KP solves weight alignment, which is only one of the six mechanisms. In the team's layerwise KP, the likely remaining problems are magnitude (Moskovitz) and rank (Boeshertz). The team's own note that normalization compounds in the first layer matches the magnitude mechanism.
- Hao's result means the team should not treat a good aggregate number as evidence that the first layer is learning. A frozen-first-layer baseline plus per-layer cosine is a cheap check that can be run offline, since an autograd reference is a measurement and not part of the learning rule.
- An SNN adds a depth-specific factor absent from most of this literature: the surrogate derivative multiplies the chained signal at each layer, and it shrinks when neurons sit far from threshold. So sparsity and vanishing credit may be directly coupled. I found no paper measuring this.

### Gaps
- I found no paper measuring alignment angle per layer in a deep LIF network trained by FA, DFA or KP.
- I found no paper measuring effective rank of the error signal in spiking networks.
- No spiking source I found documents layer-rate collapse under FA, DFA or KP. Hao's scale runaway is a rate-network analogue, and the mapping to spiking rates is mine.
- The original Lillicrap et al. angles were not verified. The full-text fetch was blocked, so only the [abstract](https://pubmed.ncbi.nlm.nih.gov/27824044/) was seen.

## Which remedies have a measured effect?

### Takeaway
The largest measured gains in rate networks come from learned or sign-concordant feedback and from normalization. The normalization evidence conflicts by feedback type: it helps chained FA strongly and hurts DFA on CNNs. Layer-local error signals are the best-performing family in deep SNNs so far.

### Cited Findings

**Learned feedback (KP, weight mirrors, sign methods)**
- KP and weight mirrors nearly match BP on ImageNet (numbers in the first section). Sign-symmetry on ResNet-18: 37.91% top-1 error versus BP 33.14, FA 90.52, and FA with BP in the last layer 73.01 — [Xiao et al. 2018](https://arxiv.org/abs/1811.03567)
- Uniform sign-concordant feedback (FA-uSF) reached CIFAR-10 errors of 13.1 (BP 11.0, FA 35.6) and ImageNet 60.1 or 54.4 with strict norm matching (BP 45.5, FA 94.5) on the deeper model — [Moskovitz et al. 2018](https://arxiv.org/abs/1812.06488)
- Product Feedback Alignment on ResNet-18 ImageNet: PFA 68.46%, PFA-o 69.30%, BP 69.69%, sign feedback 64.63%. It adds an extra neuron population — [Li Ji-An et al., v2 October 2025](https://arxiv.org/abs/2405.20594)
- Learned feedback was essential in burst-dependent plasticity: 20.1% CIFAR-10 error, and fixed feedback did much worse — [Payeur et al. preprint](https://www.biorxiv.org/content/10.1101/2020.03.30.015511v2), published in [Nature Neuroscience 2021](https://www.nature.com/articles/s41593-021-00970-x.pdf)
- KP's decay couples symmetrization with L2 regularization of forward weights, so any decay rate is a compromise. A rule acting only on feedback weights avoids that coupling — [Spike-based alignment learning, 2025](https://arxiv.org/abs/2503.02642)
- Direct KP convergence strictly holds only for the last layer, because other hidden layers have a dimensionality mismatch between feedback and forward matrices — [DKP-PC 2026, Appendix](https://arxiv.org/abs/2602.15571)

**Feedback normalization and scale**
- Norm matching helps. Moskovitz found constraining feedback norms worked better than Batch Manhattan — [Moskovitz et al. 2018](https://arxiv.org/abs/1812.06488)
- Feedback normalization for DFA, CIFAR-10: fully connected 46.46% with, 43.46% without; CNN 62.65% with, 57.90% without — [Launay et al. 2019](https://arxiv.org/abs/1906.04554)
- Batch Manhattan evidence conflicts. [Liao et al.](https://arxiv.org/abs/1510.05067) call it useful, [Moskovitz et al.](https://arxiv.org/abs/1812.06488) found it reduced performance, and [Xiao et al.](https://arxiv.org/abs/1811.03567) preferred plain SGD for sign-symmetry but say it may help FA.

**Batch and layer normalization in the forward path (conflicting)**
- Helps chained FA: BN turned ResNet-18 FA from 1.4% to 37.1% on CIFAR-100, and from 14.5% to 55.8% on STL-10. BN reduced depth degradation and raised alignment and gradient dimensionality. Muon alone gave 25.3% on CIFAR-100, and Muon plus BN 46.1%, against BP's 71.9-76.8%. On a 4-conv FA network, Muon reached 69.5% versus AdamW 59.5% — [Boeshertz et al. 2026](https://arxiv.org/abs/2606.11123)
- Required in earlier work: BN or Batch Manhattan were needed for asymmetric rules to work — [Liao et al. 2016](https://arxiv.org/abs/1510.05067)
- Hurts DFA: a 3-conv CNN fell from 62.65% to 48.50% with BN, and fully connected fell slightly from 46.46% to 45.73% — [Launay et al. 2019](https://arxiv.org/abs/1906.04554)
- Akrout passed only the scale parameter σ of BN to the feedback path. BN position barely affected BP, FA, KP or weight mirrors, but sign-symmetry did better with BN before ReLU — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391)
- Terminal LayerNorm can invalidate cosine measurements when scale explodes — [Hao et al. 2026](https://arxiv.org/abs/2606.21126)

**Skip feedback and DFA variants**
- Depth robust on easy tasks ([Nøkland 2016](https://arxiv.org/abs/1609.01596)) but weak on deep conv ([Launay et al. 2019](https://arxiv.org/abs/1906.04554)).
- GrAPE aligns feedback using forward-mode Jacobian estimates. On CIFAR-100 VGG-16: DFA 1.00, GrAPE 32.40, GrAPE plus BP calibration 56.93, BP 70.33. On ResNet-56: DFA 24.29, GrAPE 29.33, with calibration 66.92, BP 71.42 — [Caillon et al., ICLR 2026, via third-party notes](https://en.papernotes.org/ICLR2026/others/scaling_direct_feedback_learning_with_jacobian_alignment_guarantees/). Listing: [ICLR 2026](https://mlanthology.org/iclr/2026/caillon2026iclr-scaling/). The best results need occasional BP steps.
- Low-rank SVD-Space Alignment gets errors close to BP (LeNet 16.27 vs 15.92, ResNet-56 9.72 vs 7.83, ResNet-18 ImageNet 33.41 vs 30.39), where plain DFA is at 37.59, 32.02 and 82.45. Removing its local cross-entropy loss collapsed accuracy to 27.05% from 92.70% in the ablation. So much of its gain comes from a local loss and not from feedback alone — [Roy et al., October 2025](https://arxiv.org/abs/2510.25594)
- Sparse feedback gives only a small accuracy drop with an extremely sparse matrix — [Crafton et al. 2019](https://arxiv.org/abs/1903.02083)

**DRTP**
- Target projection without error feedback: FC1-500 MNIST error 4.61% (BP 1.65, DFA 1.76), and CIFAR-10 53.92% (BP 48.45, DFA 49.62). Better than shallow learning (8.25% and 58.83%), but behind DFA — [Frenkel et al., Frontiers 2021](https://arxiv.org/abs/1909.01311)

**Layer-local classifiers and auxiliary heads**
- Greedy local losses: similar to BP for fully connected MNIST and CIFAR — [Belilovsky et al.](https://arxiv.org/abs/1901.08164). Nøkland and Eidnes report near-BP VGG CIFAR-10, but [secondary sources](https://sotaverified.org/papers/training-neural-networks-with-local-error) give 3.60% and 7.8% for different variants, and I did not resolve this against the [paper](https://arxiv.org/abs/1901.06656).
- CLAPP (self-supervised, layer-local, rate network) reached 73.6% linear accuracy on STL-10 at layer 5 of a VGG-6, with accuracy rising with layer number up to layers 5-6 — [Illing et al., NeurIPS 2021](https://arxiv.org/abs/2010.08262)

**Target propagation**
- CIFAR-10 locally connected error: DTP 39.47 (parallel), AO-SDTP 40.05, FA 37.44, BP 32.41. ImageNet top-1 error was 98-99% for target propagation variants — [Bartunov et al. 2018](https://arxiv.org/abs/1807.04587)

**Activity regulation and adaptive thresholds**
- Online threshold stabilization plus online renormalization: CIFAR-10 95.20% on ResNet-19, CIFAR-100 77.86%. This runs on online training that keeps spatial backprop, so it is not backward-free — [Zhu et al., ICLR 2024](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICLR/2024/online_stabilization_of_spiking_neural_networks__94c5b414.txt)
- See the spiking table in the next section for local cases.

**Ensemble feedback**
- I found no paper that averages an ensemble of feedback matrices. The nearest are product feedback (two matrices in series, [Li Ji-An et al.](https://arxiv.org/abs/2405.20594)) and burst ensembles, which are populations of neurons and not feedback ensembles ([Payeur et al.](https://www.nature.com/articles/s41593-021-00970-x.pdf)).

### Inferences
- The BN conflict is probably about feedback topology and not a contradiction. Chained FA gains from richer activations in the rank story, while DFA's alignment depends on the error projection staying aligned with a layer whose output BN rescales per batch. This is my interpretation, and neither paper compares the two directly.
- If that is right, BN-like normalization should be tested on layerwise only and treated as high-risk on `feedback_path="direct"`.
- The rank result suggests a cheap experiment before any new rule: measure effective rank of the signal arriving at layer 1 versus layer L under the current setup.
- SSA's ablation suggests a warning for all "structured feedback" claims: check whether a local loss is doing the work.

### Gaps
- Muon has no spiking test that I found.
- GrAPE numbers come from third-party notes because the OpenReview PDF did not download. Verify against the paper before quoting.
- Local error-signal accuracy figures for Nøkland and Eidnes need checking against the paper.

## Which remedies have been shown in SNNs, with depth, dataset and accuracy?

### Takeaway
Deep spiking results without spatial backprop exist, but mostly on event-camera data, and the strongest ones use layer-local error generation and not feedback alignment. I found no KP result in a deep LIF network, and no chained FA spiking result beyond small networks. The team's 97.58% at 2 x 128 appears competitive with the published spiking FA or DFA numbers at similar depth, though widths differ.

### Cited Findings

Table values are as reported by each paper or the cited table. All entries are spiking forward networks.

| Method (date) | Depth / architecture | Dataset | Accuracy | Backward-free? | Source |
|---|---|---|---|---|---|
| eRBP (2017) | 784-200-200-10 | PI-MNIST | 96.96 (eRBP), 97.65 (peRBP); GPU RBP 97.92, BP 98.2 | Yes, random broadcast | [Neftci et al.](https://arxiv.org/abs/1612.05596) |
| eRBP as cited | 784-500-500-10 | MNIST | 97.64 | Yes | [aDFA table](https://arxiv.org/abs/2409.07776) |
| DeepTempo (2021) as cited | 784-500-500-10 | MNIST | 95.70 | Yes, DFA | [aDFA table](https://arxiv.org/abs/2409.07776) |
| SNN-BA as cited | 784-630-370-10 | MNIST | 97.05 | Yes, DFA | [aDFA table](https://arxiv.org/abs/2409.07776) |
| GLSNN (2020) | 5 hidden layers per citing table | MNIST / F-MNIST | 98.62 / 89.05 | Yes, random global plus STDP | [Zhao et al.](https://www.frontiersin.org/articles/10.3389/fncom.2020.576841/full), [depth from aDFA table](https://arxiv.org/abs/2409.07776) |
| aDFA (2024) | 784-1000-10 (1 hidden) | MNIST / F-MNIST | 98.10 / 87.46 best | Yes, no surrogate needed | [aDFA paper](https://arxiv.org/abs/2409.07776) |
| SDFA (2025) | 2-5 FC layers | N-MNIST | 97.92, 97.97, 97.95, 97.82 (BP 98.52 to 97.87) | Yes, DFA | [PipeSDFA](https://arxiv.org/abs/2507.15603) |
| SDFA (2025) | 3 FC | SHD | 73.29 (BP 74.09) | Yes | [PipeSDFA](https://arxiv.org/abs/2507.15603) |
| SDFA (2025) | 5 conv + 2 FC | DVS-Gesture | 93.75 (BP 95.14) | Yes | [PipeSDFA](https://arxiv.org/abs/2507.15603) |
| SDFA (2025) | VGG-11 | DVS-Gesture / N-Caltech101 | 92.36 / 64.38 (BP 88.92 / 59.53) | Yes | [PipeSDFA](https://arxiv.org/abs/2507.15603) |
| Tempotron DFA (2025) | 2 hidden x 128 | Cartpole, acrobot, bandit | Reinforcement learning, no accuracy | Yes, DFA | [TeDFA](https://2025.ccneuro.org/abstract_pdf/Overwiening_2025_TeDFA-delta_Temporal_integration_deep_spiking_networks.pdf) |
| Random broadcast plus homeostasis (2026) | 3 recurrent layers | MNIST | about 97.12 | Yes, three-factor | [Tang and Xie preprint](https://arxiv.org/abs/2605.00402) |
| DECOLLE (2018) | 3-conv | DVS-Gesture | 95.54 as cited | Yes, fixed local readouts | [Kaiser et al.](https://arxiv.org/abs/1811.10766), [TP table](https://arxiv.org/abs/2509.13053) |
| DECOLLE reimplemented | ResNet-18 / ResNet-19 / SEW-ResNet-34 | CIFAR-10 / CIFAR-100 / ImageNet | 62.05 / 33.89 / 16.26 | Yes | [STDL table](https://arxiv.org/abs/2506.01117) |
| ELL | Same | Same | 88.40 / 66.48 / 48.99 | Local head per layer | [STDL table](https://arxiv.org/abs/2506.01117) |
| TESS (2025) | VGG-9 | CIFAR-10 / CIFAR-100 / DVS-Gesture / CIFAR10-DVS | 92.55 / 70.00 / 98.56 / 75.00 | Yes, fully local | [TESS paper](https://arxiv.org/abs/2502.01837) |
| Traces Propagation (2025) | VGG-9 | DVS-Gesture / DVS-CIFAR10 | 98.18 / 71.39 (BPTT 98.56 / 76.40) | Yes, contrastive, forward only | [TP](https://arxiv.org/abs/2509.13053) |
| ETLP (2023) | Feed-forward, shallow | N-MNIST / SHD | 97.90 / 63.04 | Yes, DRTP plus traces | [TP table](https://arxiv.org/abs/2509.13053) |
| Spiking forward-forward (2025) | 3072-2000-2000 | CIFAR-10 | 51.05 (table also says 54.04 for a wider net) | Yes, layer-local | [Ghader et al.](https://arxiv.org/abs/2502.20411) |
| FFGAF-SNN (2025) | 3 hidden layer blocks | MNIST / F-MNIST / CIFAR-10 | 99.58 / 92.13 / 75.64 | Layer-local | [FFGAF-SNN](https://arxiv.org/abs/2507.23643) |
| BRP (2021) | Conv plus FC | MNIST / CIFAR-10 / DVS-Gesture | 99.01 / 57.08 / 80.90 | Yes, label-based target-style | [BRP paper](https://arxiv.org/abs/2010.04434) |
| STDL (2025) | ResNet-18, ResNet-19, SEW-ResNet-34 | CIFAR-10 / CIFAR-100 / ImageNet | 94.99 / 78.91 / 69.87 | No, backprop within blocks | [STDL](https://arxiv.org/abs/2506.01117) |

Further findings:
- A 2026 survey places DFA and DRTP rules as spatially local, and describes Traces Propagation as among the few fully local rules reported to scale to deep convolutional backbones. It says the central challenge is keeping performance as depth grows — [NeuroTrain survey, May 2026](https://arxiv.org/abs/2605.15058)
- Fully local TESS is reported at 205-661× fewer MACs than BPTT on its comparisons — [TESS](https://arxiv.org/abs/2502.01837)
- A layer-wise split with one-layer subnetworks and linear classifiers fell to 88.4% against STDL's 94.99% on CIFAR-10 ResNet-18. Layer-wise splitting is the weak form of this family — [STDL](https://arxiv.org/abs/2506.01117)
- DECOLLE's first-layer local classifier had low accuracy, and layers two and three improved on it, which the authors take as the network using depth — [Kaiser et al.](https://arxiv.org/abs/1811.10766)
- Spiking networks trained with FA, DFA and local errors were more robust to adversarial attacks than BP on spiking LeNet-5 CIFAR-10 — [2025 adversarial robustness study](https://arxiv.org/abs/2504.08897). The likely reason is that attacks use poorer gradients, so this says nothing about credit quality.
- Burst-dependent plasticity: 1.1% error on MNIST, 20.1% on CIFAR-10, 56.1% top-5 on ImageNet. The authors call this an ensemble-level rule. These numbers are from an ensemble-level network, so I treat them as rate-level results and not LIF-level ones — [Payeur et al. preprint](https://www.biorxiv.org/content/10.1101/2020.03.30.015511v2)
- Spiking alignment circuits (SAL, RDD) have learned feedback weights in a spiking network, but forward learning in that benchmark ran in a separate classical ConvNet, so this is not a full SNN classification result. FA had the largest misalignment, and KP symmetrized perfectly after about 100 epochs — [SAL 2025](https://arxiv.org/abs/2503.02642)
- Phaseless alignment learning is a cortical microcircuit method for feedback learning, shown on teacher-student, Yin-Yang, MNIST and an autoencoder — [PAL paper](https://arxiv.org/abs/2212.10249)

### Inferences
- No rule in the table shows FA or KP holding accuracy at CIFAR level in a backward-free spiking network with 3+ layers except the local-error family. TESS is the closest analogue to the team's constraints: three-factor style, no backward path, and fixed projections at each layer.
- SDFA's VGG-11 beating BP is suspicious. BP's VGG-11 at 88.92 sits below its own smaller ConvNet at 95.14, which suggests an under-tuned baseline or an overfitting regime. Do not cite this as DFA beating BP.
- SDFA's N-MNIST flat curve from 2 to 5 layers is real evidence that spiking DFA does not collapse with depth on easy data, but it does not say deep layers are useful. Hao's frozen-baseline check would be needed.
- The team's 2-layer gap of 0.25 points to its own BP reference at 97.58 vs 97.83 is at least as tight as the peRBP gap in the table, on a narrower network. This is a qualified comparison, since encodings, widths and timesteps differ.
- TESS and Traces Propagation report on mostly convolutional, batch-trained settings, so results may not carry to the team's MLP LIF setup without testing.

### Gaps
- I found no spiking KP depth result. The closest is the SAL benchmark above. Search coverage here is limited, so absence is not proof.
- I found no target propagation with depth in LIF networks. BRP is the nearest.
- I found no spiking evaluation of learned feedback in a full classification SNN deeper than a few layers.
- I found no CIFAR-10 result for a fully connected, backward-free LIF network with 3+ hidden layers above the forward-forward numbers.
- Table entries marked "as cited" come from another paper's comparison table and were not checked at the source. Several tables were extracted from PDFs where columns needed manual realignment, notably SDFA and eRBP. I rebuilt SDFA's by matching 9 values per column, so verify before quoting. ETLP depth is my reading of "shallow" from context. Traces Propagation's prose gaps (0.33, 4.78 and 3.38 points) differ slightly from what its table implies (0.38, 5.01 and 3.61), so one of the two is off.

## Why do early layers stay dense under layerwise feedback, and what controls first-layer firing rate?

### Takeaway
No paper I found studies this directly, so most of this section is inference. The strongest hypothesis from the team's own code is that the normalization gain rises when the next layer gets sparser, which would feed a large signal to layer 1 exactly when sparsity is pressed. The levers with evidence are per-layer rate regularization, per-layer homeostatic thresholds and per-layer normalization tied to threshold.

### Cited Findings

**Direct evidence on the phenomenon**
- Project record: fixed random direct to layer 1 plus KP on layer 2 left layer 1 at a 36% rate. Three hidden layers on F-MNIST and CIFAR-10 kept layer 1 dense. Raising `threshold_target` to 0.08 at 2 x 128 closed the depth-matched gap from -0.91 to -0.43 points with a 29% SOP advantage — `neuron-games/docs/EXPERIMENT_SUMMARY.md`, lines 223, 230, 244-251.
- Project code: `feedback_normalize` divides each chained signal by the next layer's mean surrogate derivative, as one scalar per layer and window. Thresholds move by `threshold_eta * (rate - threshold_target)`, per hidden neuron, with one shared target, clamped to [0.1, 5.0] — `neuron-games/src/neuron_games/config.py` lines 121-123 and 159-167, `game.py` lines 182-189.

**Related evidence from the literature**
- Rate per layer varies by architecture and is not always highest early. In a depth-estimation SNN, firing rates rose toward the output — [StereoSpike 2021](https://arxiv.org/abs/2109.13751). A 2026 paper argues firing rates attenuate with depth, but this is a theoretical argument and not a measured breakdown — [Direct-to-Event transfer](https://arxiv.org/abs/2605.07207)
- Align-then-memorise starts in lower layers, and in the linear DFA setup the first layer does all the learning — [Refinetti et al. 2021](https://arxiv.org/abs/2011.12428)
- Magnitude mismatch is a product across layers — [Moskovitz et al. 2018](https://arxiv.org/abs/1812.06488)
- Direct-coded first layers cost about 22-27% of total energy in one study, because they use MACs. This is a coding effect, not a learning one — [Frontiers 2022](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.815258/full)

**Controls with evidence**
- Per-layer regularization: DECOLLE used a regularizer that keeps membrane potential below threshold on average, and an activity regularizer enforcing a minimum rate per layer — [Kaiser et al.](https://arxiv.org/abs/1811.10766)
- Per-layer bounds: a soft upper bound of about 10 Hz per hidden layer plus a lower bound penalizing neurons that never spike — [Rossbroich et al. 2022](https://iopscience.iop.org/article/10.1088/2634-4386/ac97bb)
- Homeostatic threshold: slow target-rate threshold adaptation kept activity stable across layers in a three-factor random-feedback network with 97.12% on MNIST. The paper reports no per-layer rates that I saw — [Tang and Xie 2026](https://arxiv.org/abs/2605.00402)
- Layer-level homeostasis: AHSAR regulates excitability from layer-wise firing rates but is built for surrogate-gradient backprop training — [AHSAR, December 2025](https://arxiv.org/abs/2512.05015)
- Threshold-linked normalization: tdBN ties normalization to threshold ([Zheng et al.](https://arxiv.org/abs/2011.05280)), BNTT shows time-indexed BN acts like varying the threshold over time ([Kim and Panda](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2021.773954/full)), and MPBN folds normalization into the threshold at inference, with a stated caveat that threshold change alone does not guarantee equivalence when T > 1 ([MPBN paper](https://arxiv.org/abs/2308.08359)). All of these are trained with BPTT.
- Rate stability links layers: input-current statistics depend strongly on the previous layer's spikes, so stabilizing each layer's rate matters for the next — [Zhu et al. 2024](https://mlanthology.org/iclr/2024/zhu2024iclr-online)
- Weight normalization was used to stabilize firing across a Traces Propagation network — [TP](https://arxiv.org/abs/2509.13053)
- Dead-neuron recovery: Rouser learns thresholds to revive silent neurons, in gradient-based training — [Rouser](https://ar5iv.labs.arxiv.org/html/2407.19566)

### Inferences

These are hypotheses to test, listed by how directly they connect to the observed behavior.

1. **Gain feedback loop.** The gain into layer l is about 1 / mean(h of layer l+1). A sparser layer l+1 has more membranes far from threshold, so mean h falls and the gain rises. With L layers, the gains multiply into layer 1. Pressing sparsity on upper layers therefore raises the signal into the first layer. This fits why raising `threshold_target` to 0.08 improved things: higher rates above should mean a smaller gain. I have not verified this numerically. I also read only the config comment and call site, not `feedback.py`, so any existing cap on the gain is unknown. Test: log the gain per layer per window, and rerun with a capped or EMA-smoothed gain.
2. **Normalization removes the natural shrink.** BP's signal to layer 1 falls as upper layers saturate or go quiet. Dividing out mean h removes that fall, so layer 1 may keep receiving a full-size update late in training. Moskovitz's product argument predicts a mismatch here in magnitude and not direction.
3. **A shared target cannot fit an unequal layer.** Layer 1 sees the raw input stream, while later layers see gated input. A single `threshold_target` may be right for neither. `db02d` is the direct test.
4. **Check whether the homeostat is actually at its limit.** At equilibrium, a neuron not at the clamp should fire at its target. If layer 1 remains well above 0.08 with `threshold_adapt` on, then thresholds are at the 5.0 clamp, or weights are outrunning `threshold_eta`, or the run had adaptation off. The record does not say whether the 36% run used adaptation. Test: log the fraction of layer 1 neurons at the clamp, and the theta trajectory.
5. **Layer 1 rate drives SOPs by construction.** Its spikes times its fan-out is the layer-1-to-2 SOP count, so a dense layer 1 costs energy even when accuracy is fine. This is arithmetic, not a learning effect.
6. **Memorization load.** Refinetti's result suggests lower layers absorb the task fitting first. This was shown for DFA in rate networks and may not transfer, so it is the weakest of these.
7. **Sparsity pressure may be outcompeted.** If the task term is held at constant scale by normalization and the energy term is not, then `mu` effectively weakens at layer 1. I did not read how the energy term enters the update, so this needs checking.

Suggested order of experiments: gain logging and clamp logging first, since they are cheap and decide between hypotheses 1 and 4. Then per-layer `threshold_target`, then a capped gain or an RMS-based normalization.

### Gaps
- I found no paper that measures first-layer rate under FA, DFA or KP in an SNN, or that compares it to BP at matched accuracy.
- I found no study of input scale as a control for first-layer rate under local rules. Encoding is out of scope here, but this remains the most obvious uncontrolled variable.
- I found no local-rule study of per-layer threshold targets.

## Which remedies preserve the local-rule claim and the energy comparison?

### Takeaway
Per-neuron homeostasis, per-layer rate penalties, fixed local error projections, per-neuron weight normalization and a bounded gain all keep both claims. BN keeps the no-backward constraint but adds inference cost and non-local batch statistics unless folded away. GrAPE's strong results, STDL and anything with BP anchors break the constraint.

### Cited Findings
- Spike-driven inference is cheaper than MAC-based layers, and first-layer MACs dominate direct-coded energy — [Frontiers 2022](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.815258/full), [Rate or direct coding 2022](https://arxiv.org/abs/2202.03133)
- MPBN can be folded into a threshold at inference, but not exactly for T > 1 — [MPBN paper, 2023](https://arxiv.org/abs/2308.08359)
- Online training has difficulty with BN because early timesteps lack future information. OSR computes running mean and variance over time — [Zhu et al. 2024](https://mlanthology.org/iclr/2024/zhu2024iclr-online)
- GrAPE needs BP calibration passes for its best numbers, at about 0.5% of BP's backward passes on one setup, plus forward-mode JVPs — [third-party notes on Caillon et al.](https://en.papernotes.org/ICLR2026/others/scaling_direct_feedback_learning_with_jacobian_alignment_guarantees/)
- Muon orthogonalizes a whole update matrix, usually with a Newton-Schulz approximation of the SVD — [Boeshertz et al. 2026](https://arxiv.org/abs/2606.11123)
- STDL keeps backprop inside blocks — [STDL](https://arxiv.org/abs/2506.01117). TESS generates error locally through a fixed matrix with no backward path — [TESS](https://arxiv.org/abs/2502.01837)
- Reasonable accuracy and positive cosine did not show that deep blocks were trained, since FA and DFA failed to beat a frozen-block baseline. A depth claim for a local rule needs that baseline — [Hao et al. 2026](https://arxiv.org/abs/2606.21126)

### Inferences

The verdicts below are my judgment against the team's stated constraints.

| Remedy | No autograd backward pass | Synapse or neuron local | Inference energy comparison | Verdict |
|---|---|---|---|---|
| Per-neuron threshold homeostasis, per-layer targets | Yes | Yes | Clean, no added SOPs. Thresholds are state, so declare them. | Adopt |
| Per-layer rate penalty on own activity | Yes | Yes | Clean | Adopt |
| Bounded or smoothed feedback gain | Yes | One scalar per layer, already in use | Clean | Adopt, first test |
| Per-neuron weight normalization | Yes | Yes | Clean if weights are rescaled in place | Test |
| KP on layerwise path | Yes | Yes, given matched updates | Clean | Keep. Decay is a compromise. |
| Separate feedback decay (`feedback_decay_hidden`) or feedback-only alignment | Yes | Yes | Clean | Keep. Check that W also decays with B, or the KP convergence argument weakens. |
| Direct KP on all hidden layers (`db02c`) | Yes | Yes | Clean | Test with low expectations. Convergence guarantee holds only for the last layer. |
| Fixed local error projection per layer (DECOLLE, TESS style) | Yes | Yes, with a fixed matrix | Clean at inference. Training-time cost must be counted if training energy is claimed. | Strongest new candidate for layer 1 |
| Trained local head | One-hop gradient needs a local rule | Partly | Clean at inference if the head is discarded | Possible. Head transport must be handled by KP-style updates. |
| Forward-forward or contrastive layers (TP) | Yes | Yes | Second forward pass at training only | Accuracy so far is lower on static images |
| Sign-concordant feedback | Yes | Needs sign transport | Clean | Rate-network evidence only. Weak fit, as KP already beats it. |
| Weight mirrors, SAL | Yes | Yes, but needs a separate mirror phase | Training overhead | Not needed while KP works |
| Batch norm on layerwise | Yes, pass σ only | No, needs batch statistics | Adds multiplies per neuron and timestep, unless folded. Folding is inexact for T > 1. | Test on layerwise only, and report the cost |
| Batch norm on direct | Yes | No | Same | Avoid, since [Launay](https://arxiv.org/abs/1906.04554) saw a large drop |
| Muon optimizer | Yes | No, matrix-wide operation | Clean at inference | Useful as a diagnostic of the rank theory, not as a claimed local rule |
| Product feedback (PFA) | Yes | Yes, with extra neurons | Extra training population | Hold, adds feedback SOPs |
| GrAPE without BP anchors | Yes, forward-mode only | No | Clean at inference | Weak alone on conv: 32.40 on VGG-16 |
| GrAPE with BP anchors, STDL, OTTT, OSR | No | No | Not applicable | Rule out |

Two reporting rules follow from this.
- Report training and inference energy separately. Local heads and feedback traffic change only the training figure.
- Compare at matched accuracy and matched rate per layer, because a dense layer 1 can hide behind a good total SOP figure.

### Gaps
- I found no paper that reports both per-layer firing rates and energy for a backward-free deep SNN at matched accuracy to BP.
- Whether BN folded into thresholds stays accurate under three-factor learning is untested in the sources I found.
- The verdict that a one-hop trained head can run on a KP-style update is my reasoning and has no source.
</content>
</invoke>
