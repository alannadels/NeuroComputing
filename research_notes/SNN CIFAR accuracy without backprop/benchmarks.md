# CIFAR-10 / CIFAR-100 accuracy for spiking networks trained without BPTT

Search date: 2026-11-06. Reference system: LIF MLP, 1 hidden layer (W=512), T=25, Bernoulli rate encoding, leaky readout, Kolen-Pollack / fixed random feedback with three-factor updates, about 53-54% on CIFAR-10, with a guard that forbids autograd backward passes in the learning rule.

How numbers were read: most values come from `pdftotext` extraction or rendered page images of the primary PDFs. Multi-column tables sometimes extract out of order. Values marked "row inferred" were re-aligned by me and should be checked against the PDF before being quoted in a paper. All accuracies are test accuracy (%) unless noted.

## For each family, what is the best CIFAR-10 / CIFAR-100 accuracy reported, and does each result pass a strict "no backward pass" reading?

### Takeaway
Under a strict reading, the best spiking result I found is OPZO at 85.74% on CIFAR-10 and 60.93% on CIFAR-100 (5-layer conv, three-factor form, noise injection, learned direct feedback), with spiking DFA at 79.90% / 49.50% on the same network. Neither paper row confirms the absence of autograd at code level. Adding per-layer local readouts lifts OPZO to 89.42% / 64.77%, which is layer-local but not automatically guard-compliant. Everything above about 90% uses spatial backprop across layers, a BP-trained teacher, or BP inside multi-layer blocks. Layer-local autograd and the team's guard are not the same thing, so each result is classified separately below.

### Cited Findings

**Verdict legend, applied to the team's guard**
- **PASS**: no gradient crosses layers, no weight transport, and the rule can run without an autograd backward call.
- **PASS-sym**: no backward pass, but the rule relies on symmetric or tied weights (equilibrium propagation). This is weight transport in another form.
- **LOCAL-AD**: no gradient crosses between layers, but the update differentiates through a layer, a local readout, or a block. This is not the same as the guard. An autograd implementation would trip it. A single-layer version can be rewritten analytically and could pass, but a multi-layer block cannot.
- **FAIL-SPATIAL**: backprop across layers at each time step, usually with weight transport. No BPTT, but it still has a full backward pass.
- **FAIL-BPTT**: backprop through both time and layers.
- "Autograd n/s" means the paper does not state the implementation. Verdicts in those rows are my reading of the method (see Inferences).

**A. Online and forward-in-time training (the spatial backward pass remains)**

| Method (date) | CIFAR-10 | CIFAR-100 | Architecture | Params | T | Encoding | Spiking | Credit path / weight transport | Strict verdict |
|---|---|---|---|---|---|---|---|---|---|
| [OTTT](https://ar5iv.labs.arxiv.org/html/2210.04195) (Oct 2022, NeurIPS) | 93.52 mean, 93.73 best | 71.05 mean, 71.11 best | VGG with sWS, conv | n/s | 6 | Static input each step; paper does not name a scheme | Yes | Per-step error crosses layers via a product of layer derivatives; written as a three-factor form with global modulator. Forward-weight reuse is my inference | FAIL-SPATIAL |
| [SLTT](https://ar5iv.labs.arxiv.org/html/2302.14311) (Feb 2023, ICCV) | 94.44 ± 0.21, best 94.59 | 74.38 ± 0.30, best 74.67 | ResNet-18, conv | n/s | 6 | n/s | Yes | Algorithm 1 propagates error from layer L to 1 at each step; only temporal routes dropped | FAIL-SPATIAL |
| [Online Stabilization](https://proceedings.iclr.cc/paper_files/paper/2024/file/eb261df4322a8bd0a73093c4d8a0d02d-Paper-Conference.pdf) (ICLR 2024) | 95.20 (ResNet-19), 94.35 (VGGSNN) | 77.86 (ResNet-19), 76.48 (VGGSNN) | Conv | n/s | 4 | n/s | Yes | Online, spatial BP (inferred from the OTTT lineage) | FAIL-SPATIAL |
| [NDOT](https://proceedings.mlr.press/v235/jiang24a.html) (Jul 2024, ICML) | About 94.9 at T=6 (row inferred) | 76.61 (NDOT-O, Table S1) | VGG-11 with WS, conv | n/s | 6 | n/s | Yes | Forward-in-time; derived from BPTT, spatial BP kept (inferred) | FAIL-SPATIAL |

**B. Spatial credit without a full backward pass (closest to the team's rule)**

| Method (date) | CIFAR-10 | CIFAR-100 | Architecture | T | Spiking | Credit path / weight transport | Layer-local autograd | Strict verdict |
|---|---|---|---|---|---|---|---|---|
| [Spiking DFA baseline inside OPZO](https://arxiv.org/abs/2407.12516) (Jul 2024; [listed at ICLR 2026](https://iclr.cc/virtual/2026/poster/10011366)) | 79.90 ± 0.15 | 49.50 ± 0.13 | 5-layer conv: 128C3-AP2-256C3-AP2-512C3... | 6 | Yes | Direct random feedback, no transport | Autograd n/s; one-layer surrogate factor only | PASS (autograd n/s) |
| DFA with local readouts, [same paper](https://arxiv.org/abs/2407.12516) | 82.38 ± 0.22 | 54.76 ± 0.21; 54.17 ± 0.54 on 9-layer with LL and IGL | Same, FC readout per layer | 6 | Yes | Direct feedback plus a supervised loss per layer | Local readout gradient (LL) | LOCAL-AD (one-layer readout, can be analytic) |
| [OPZO](https://arxiv.org/abs/2407.12516) no local loss | 85.74 ± 0.15 | 60.93 ± 0.16 | Same | 6 | Yes | One forward pass with noise injection, momentum-learned direct top-down feedback, three-factor form | Autograd n/s | PASS (autograd n/s) |
| [OPZO with LL](https://arxiv.org/abs/2407.12516) | 89.42 ± 0.16 | 64.77 ± 0.16; 66.13 ± 0.15 on 9-layer with LL and IGL | Same, FC readout per layer | 6 | Yes | As above plus per-layer readout | Local readout gradient | LOCAL-AD (one-layer readout, can be analytic) |
| Spatial BP baseline, [same paper](https://arxiv.org/abs/2407.12516) | 89.99 ± 0.06 | 64.82 ± 0.09; 65.96 ± 0.52 on 9-layer | Same | 6 | Yes | Reference only | Yes | FAIL-SPATIAL |
| [sFA, event-driven BP](https://arxiv.org/abs/2505.13741) (May 2025) | 89.48 ± 1.05 (VGG-11) | 62.33 ± 0.75 (VGG-11) | VGG-7/11, temporal coding | Continuous time | Yes | Random magnitudes, signs transported each iteration; a layered backward pass still runs | Backward pass in feedback network | FAIL-SPATIAL (sign transport) |
| [Sign-symmetry, event-driven BP](https://arxiv.org/abs/2505.13741) | 91.26 ± 0.53 (VGG-11) | 65.34 ± 0.79 (VGG-11) | Same | Continuous time | Yes | Sign transport | Same | FAIL-SPATIAL |
| [Frozen BP](https://arxiv.org/abs/2505.13741) | 92.04 ± 0.49 (VGG-11) | 67.25 ± 0.62 (VGG-11) | Same | Continuous time | Yes | Weights transported at 10% frequency | Same | FAIL-SPATIAL |
| [sFA on rate-coded BPTT ResNets](https://arxiv.org/abs/2505.13741) | 55.90 ± 1.20 (ResNet-26); BP 91.82 | 28.03 ± 1.19 (ResNet-26); BP 69.37 | ResNet-18/26, rate coded | 4 | Yes | Sign transport; sign-symmetry fell to chance here (10.00 / 1.00) | BPTT | FAIL-BPTT |
| [EMSTDP with DFA](https://ar5iv.arxiv.org/html/2105.03649) (May 2021) | 64.4 simulated, 62.2 on Loihi 8-bit | Not reported | 2 conv layers pretrained offline, then FC100-FC10 trained | 64 per phase | Yes, rate-coded | DFA on dense layers | None on chip | PASS for dense layers only |

**C. Local losses (DECOLLE-style)**

| Method (date) | CIFAR-10 | CIFAR-100 | Architecture | T | Layer-local autograd | Strict verdict |
|---|---|---|---|---|---|---|
| [DECOLLE](https://arxiv.org/abs/1811.10766) original (Nov 2018) | No CIFAR results in the paper (zero CIFAR mentions in v4) | None | n/a | n/a | n/a | n/a |
| DECOLLE, [reimplemented in STDL](https://arxiv.org/abs/2506.01117) | 62.05 ± 0.63 (ResNet-18) | 33.89 ± 0.39 (ResNet-19) | Conv | 4 | Auxiliary classifier per layer | LOCAL-AD. Third-party number |
| ELL, [reimplemented in STDL](https://arxiv.org/abs/2506.01117) | 88.40 ± 0.13 | 66.48 ± 0.24 | Same | 4 | Auxiliary networks, multi-layer gradient | LOCAL-AD (multi-layer auxiliary likely, unconfirmed). Third-party number |
| [STDL](https://arxiv.org/abs/2506.01117) (Jun 2025) | 94.99 ± 0.13 (ResNet-18) | 78.91 ± 0.11 (ResNet-19) | Conv, subnetworks with auxiliary nets | 4 | BP inside each subnetwork | FAIL for the guard: multi-layer BP within blocks. BPTT on the same setup gets 95.12 / 78.83 |
| [LTL](https://arxiv.org/abs/2210.04532) (Oct 2022, NeurIPS) | Offline 95.28; online about 94.95 (ResNet-20, T=32, row inferred). Also VGG-11 offline 93.20 at T=16 | Offline 76.12; online 75.02 (ResNet-20, T=32, row inferred) | Conv | 16-32 | Local loss per layer against a pre-trained ANN teacher | FAIL in spirit: needs a BP-trained teacher. LOCAL-AD mechanically |

**D. Forward-Forward**

| Method (date) | CIFAR-10 | CIFAR-100 | Architecture | Params | T | Encoding | Layer-local autograd | Strict verdict |
|---|---|---|---|---|---|---|---|---|
| [Ghader et al. FF-SNN](https://pmc.ncbi.nlm.nih.gov/articles/PMC13144317/) (Sci Rep, 20 Mar 2026) | 54.03. [arXiv v1](https://arxiv.org/html/2502.20411v1) printed 51.05 | Not reported | MLP 3072-2000-2000 | [10,144,000 per FFGAF](https://arxiv.org/abs/2507.23643) (secondary) | 10 | Rate coding | Surrogate gradient per layer (shifted arctan); PyTorch and snnTorch | LOCAL-AD (single layer, can be analytic) |
| [FFGAF-SNN](https://arxiv.org/abs/2507.23643) (Jul 2025) | 75.64 | Not reported | Conv, 40-120-120-240 channels, BN then temporal conv | 433,600 | 10 | Trainable conv + BN encoding block | Spiking layer is a black box and receives no gradient; a block-local gradient through conv and ReLU is implied. Autograd n/s | LOCAL-AD. Spike layers not differentiated, so this is close to ANN-to-SNN style training |
| [Terres-Escudero et al.](https://arxiv.org/abs/2407.14097) (Jul 2024) | 69.60 (spiking G), 61.7 (spiking G0), analog 69.86 (row inferred) | Not reported | ResNet-18 feature extractor, then a 2-layer 512-neuron spiking head | n/s | 20 | n/s | Fast-sigmoid surrogate per layer | Not a pure SNN result. See conflict note below |

**E. Equilibrium propagation**

| Method (date) | CIFAR-10 | CIFAR-100 | Architecture | Spiking | Strict verdict |
|---|---|---|---|---|---|
| [StochEP](https://arxiv.org/abs/2511.11320) (Nov 2025) | 81.33 ± 0.18 (train 80.81) | Not reported | 5C: four conv layers 64-128-256-256 plus linear | Yes, Bernoulli-sampled binary | PASS-sym. Authors call it the first SNN trained with EP on CIFAR-10. Binary BPTT comparators in the same table: 78.92, 77.60 |

**F. Predictive coding**

| Method (date) | CIFAR-10 | CIFAR-100 | Architecture | T | Spiking | Strict verdict |
|---|---|---|---|---|---|---|
| [DiffPC](https://en.papernotes.org/ICLR2026/optimization/difference_predictive_coding_for_training_spiking_neural_networks/) ([ICLR 2026](https://iclr.cc/virtual/2026/poster/10007923)) | 65.6 (n=16), 63.3 (n=12); BP baseline 63.5. **Secondary source** | Not reported | 2 conv (5x5, stride 2) + 3 FC | 75-120 across experiments | Yes, ternary spikes | Rule is layer-local; the summary does not explain how AdamW fits. Primary PDF not retrieved |
| [PC-SNN](https://arxiv.org/abs/2211.15386) (Nov 2022, v3 Feb 2026) | 92.51 claimed in text. **Treat as unverified** | Not reported | VGG-11 / VGG-16 | n/s | Yes, TTFS from grayscale | Layer-local claimed. See conflict note below |

**G. STDP and hybrids**

| Method (date) | CIFAR-10 | CIFAR-100 | Architecture | T / coding | Strict verdict |
|---|---|---|---|---|---|
| [R-STDP head on STDP features](https://arxiv.org/abs/2308.02194) (Aug 2023) | 65.56 ± 0.38 (200 output neurons) | Not reported | CSNN-128: one unsupervised STDP conv layer plus a supervised layer | Temporal | PASS |
| [S2-STDP+PCN](https://arxiv.org/abs/2308.02194) | 62.81 ± 0.15 | Not reported | Same, 20 output neurons | Temporal | PASS |
| [SADP](https://arxiv.org/abs/2601.08526) (Jan 2026, v2 Sep 2026) | 29.90 Poisson only; 39.64 LBP+CLBP features; 70.53 on CNN features | Not reported | Single trainable layer | T=50, Poisson | PASS for the rule. The CNN features are not trained by it |
| [Unsupervised STDP](https://arxiv.org/abs/2207.02727) (Jul 2022) | 42.36 | Not reported | One conv layer (64, 5x5), 3200-neuron FC layer | Spiking | PASS |
| [NatCSNN](https://arxiv.org/abs/1909.08288) (Sep 2019) | 84.7 claimed. Outlier | Not reported | 3-layer conv, unsupervised STDP then ReSuMe | Spiking | PASS in design. The search tool reported a mismatch between its abstract and listing, which I did not resolve |

**H. Three-factor and e-prop-style rules (NeuroTrain, one common harness)**

[NeuroTrain](https://arxiv.org/abs/2605.15058) (May 2026) benchmarks these with 20 epochs and 10 Optuna trials per experiment. FC is 3072-1024-512-10, R-SNN is 3072-512-256-10, and Conv is 12C5-MP2-32C5-MP2-FC. Values were read from the rendered Figure 4.

| Rule | Conv-SNN | FC-SNN | R-SNN |
|---|---|---|---|
| BPTT | 44.9 | 35.9 | 34.3 |
| DECOLLE | 35.2 | 39.9 | N/S |
| E-prop | N/S | N/S | 42.5 (single hidden layer, 512 recurrent) |
| ESD-RTRL | 56.9 | 42.6 | 31.1 |
| ETLP | N/S | 24.9 | 26.1 |
| OSTL | N/S | 37.9 | 23.7 |
| OSTTP | N/S | 31.5 | 21.5 |
| OTTT | 49.2 | 34.9 | 35.0 |
| STSF | N/S | 27.7 | N/S |
| TP (as labelled) | 54.7 | 33.9 | 34.8 |

No CIFAR-100 appears in this figure. These are not ceilings: BPTT at 35.9% on FC is far below what the team already gets. NeuroTrain's OTTT conv number of 49.2 compares with 93.52 in the original paper, and the architecture and epoch budgets differ.

**Families with no spiking CIFAR number found**
- Spiking DRTP: no CIFAR number found. [SPOON](https://arxiv.org/abs/2005.06318) implements DRTP on-chip, and a [spiking predictive coding paper](https://arxiv.org/abs/1908.08655) uses a DRTP variant as a baseline, but I saw no CIFAR accuracy in either.
- [ST-DFA](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7082320/) reports MNIST (96.27%) and TI46 (84.88%), and no CIFAR number was found.
- [S-TLLR](https://arxiv.org/abs/2306.15220) reports DVS CIFAR10 only, about 73.9 to 75.6 versus 75.4 for BPTT on VGG-9. That is event data, not static CIFAR-10.
- Kolen-Pollack in an SNN on CIFAR: none found. [Akrout et al.](https://arxiv.org/abs/1904.05391) is non-spiking and has no CIFAR results.

**Conflicts and corrections found in the literature**
- FFGAF's Table 1 lists Terres et al. as an SNN at 69.86%. In the [Terres-Escudero paper](https://arxiv.org/abs/2407.14097) that number appears to be the analog (ReLU) column, with the spiking column at 69.60% and 61.7% (row inferred; the MNIST and FMNIST values match the same analog column). The image experiments used a ResNet-18 backbone, so this is not an FC SNN result. Which method trained the backbone was not confirmed.
- [FFGAF's table](https://arxiv.org/abs/2507.23643) labels the column "Test Er. (%)", but the values are accuracies.
- Ghader et al. differ by version: [arXiv v1](https://arxiv.org/html/2502.20411v1) has 51.05 and the [published version](https://pmc.ncbi.nlm.nih.gov/articles/PMC13144317/) has 54.03. A search snippet also gave 54.04 for 3072-3072-3072, which I did not verify in a table.
- In [Nøkland's DFA paper](https://arxiv.org/abs/1609.01596), the CIFAR-100 conv values are test errors, so 59.0 means 41.0% accuracy. A search summary had confused these.
- PC-SNN: the paper's text claims 92.51%, but the extracted [comparison table](https://arxiv.org/abs/2211.15386) is misaligned and 92.51 may sit beside a different row. A local-rule result of 92.51% from grayscale TTFS input would be far above every other local result here.
- [2601.08526 Table 1](https://arxiv.org/abs/2601.08526) gives CIFAR-10-labelled rows such as STB-STDP 87.0 in text extraction, but the dataset labels are clearly offset, so I did not use them.

### Inferences
- The strict frontier is about 80-86% on CIFAR-10 and 50-61% on CIFAR-100, all from one paper using a 5-layer conv net at T=6 with online traces. No independent replication of OPZO turned up. That is thin evidence for such an important row.
- OPZO with local readouts sits 0.57 points below spatial BP on the same network and setup (89.42 vs 89.99). OPZO may be the most informative single paper for this team, because its update has the same three-factor shape and uses a learned direct feedback.
- The local-readout gain is about 2.5 points for DFA and 3.7 for OPZO on CIFAR-10. It is about 5.3 and 3.8 on CIFAR-100. A one-layer readout has a closed-form gradient, so it could likely be written by hand without tripping the guard.
- Most high numbers do not use Bernoulli input at T=25. Most use T=4-10, normalization layers or weight standardization, and static or learned encoding. [Kim et al.](https://arxiv.org/abs/2202.03133) report that direct coding gives better accuracy than rate coding, so accuracy transfer to Bernoulli input should be expected to be below these figures. I did not measure the size of that loss.
- Verdicts for OTTT-lineage rows, OPZO, FFGAF, and StochEP depend on my reading of the method. Papers rarely state whether autograd was used per layer. OPZO's [Table 6](https://arxiv.org/abs/2407.12516) notes a manual layer-by-layer spatial BP "in a similar fashion as other methods", which suggests its rule is not built on autograd across layers, but it does not settle the question.
- sFA collapsing on rate-coded BPTT ResNets (55.90) while reaching 89.48 on temporal VGG suggests feedback-alignment accuracy depends heavily on coding and architecture, not just the rule.

### Gaps
- No CIFAR-100 result was found for any strictly local spiking rule outside the OPZO paper.
- OPZO's input encoding, and code-level use of autograd, were not confirmed. The repository was not inspected.
- DiffPC numbers come from a third-party summary. The [OpenReview entry](https://openreview.net/forum?id=iu9dbz2lB9) should be checked.
- ELL and TESS original CIFAR numbers were not retrieved. ELL appears only through STDL's reimplementation, and TESS was not found.
- Parameter counts are missing from most papers.
- NDOT's CIFAR-10 row and LTL's rows are extraction-sensitive and need checking against the PDF tables.

## What is the best known accuracy for a fully connected (non-conv) SNN on CIFAR-10, under BPTT and under local rules? Is about 55% really the MLP ceiling?

### Takeaway
About 54% is the best local-rule result for a true FC SNN that I could find, and no primary source gave a good BPTT FC SNN number. But 55% is a one-hidden-layer ceiling and a gap in the SNN literature, not a demonstrated MLP ceiling: non-spiking FC networks reach 57-58% without augmentation tricks and 74-85% with heavy regularization.

### Cited Findings
- Best local FC SNN: [Ghader et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC13144317/), 3072-2000-2000, T=10, rate coding, 54.03%. Each layer is trained with its own FF loss and a surrogate gradient.
- Best FC SNN in a common harness: [NeuroTrain](https://arxiv.org/abs/2605.15058) reports ESD-RTRL 42.6, DECOLLE 39.9, OSTL 37.9, BPTT 35.9, and OTTT 34.9 on 3072-1024-512-10 with 20 epochs.
- BPTT FC SNN: NeuroTrain's 35.9% is the only direct number found. Ghader et al. say BP-based ANNs reach "only around 58% accuracy in similar architectures", but that is an ANN figure ([source](https://pmc.ncbi.nlm.nih.gov/articles/PMC13144317/)). Several searches found no dedicated BPTT FC SNN CIFAR-10 paper.
- Spiking MLP-Mixer is not a counterexample. [Li et al.](https://arxiv.org/abs/2306.12465) report 96.08% / 80.57%, but by fine-tuning ImageNet-pretrained networks, and the patch encoder uses 3x3 convolutions. Mixer also shares weights across patches, so it is not a plain FC network.
- [Terres-Escudero et al.](https://arxiv.org/abs/2407.14097) at 69.60% is also not a counterexample, because of its ResNet-18 backbone.
- Non-spiking one-hidden-layer controls match the team's number closely. From [Frenkel et al.](https://arxiv.org/abs/1909.01311) Table 2 (row inferred, values are 100 minus error):

| Network | BP | FA | DFA | DRTP | Shallow |
|---|---|---|---|---|---|
| FC1-500, no dropout | 51.55 | 50.62 | 50.38 | 46.08 | 41.17 |
| FC1-500, flip augmentation | 54.13 | 52.89 | 52.66 | 47.27 | 41.40 |
| FC1-1000, flip augmentation | 54.99 | 53.85 | 53.76 | 48.13 | 42.60 |

- [Nøkland](https://arxiv.org/abs/1609.01596): 1x1000 tanh reaches 54.9 BP, 53.6 FA, 53.6 DFA. 3x1000 tanh with dropout reaches 57.8 BP, 53.1 FA, 57.1 DFA. Target propagation on 3x1000 gives 50.71 (from 49.29% error).
- [Hinton's FF paper](https://arxiv.org/abs/2212.13345), local receptive fields (11x11, no weight sharing), 2-3 hidden layers of 3072 ReLUs: BP 63 and 61% test (37 and 39 error), FF 59% (41 error). Hinton also notes that FC nets with 2-3 hidden layers overfit badly under BP unless very small.
- Non-spiking FC records: [Lin et al.](https://arxiv.org/abs/1511.02580) about 70% permutation-invariant, 78.62% with deformations and unsupervised pretraining. [Urban et al. as cited by Neyshabur](https://arxiv.org/abs/2007.13657) 74.3%. [Neyshabur](https://arxiv.org/abs/2007.13657) 85.19% on CIFAR-10 and 59.56% on CIFAR-100, using beta-LASSO, which learns local connectivity. The same paper's table lists 75.12% for a 3-FC network.

### Inferences
- The team's 53-54% with 512 units already matches or beats non-spiking BP without augmentation (51.55) and sits level with BP plus flip augmentation (54.13). Their model is close to the limit of a one-hidden-layer net with this input. More tuning of the rule alone is unlikely to add much.
- Three separate limits are stacked: width and depth, overfitting, and spatial structure. Non-spiking results suggest that going from one to three hidden layers with dropout adds about 3 points, and local receptive fields without weight sharing add several more.
- Local receptive fields without weight sharing may be the most promising MLP-compatible change. Hinton's 59% with FF is a local-rule, weight-sharing-free figure. No spiking replication was found.
- Likely bands for this team. These are my estimates, not reported values:
  - Same MLP, strict rule: 54-56%.
  - Deeper or wider FC with regularization and augmentation: 56-60%.
  - Local receptive fields, no weight sharing: 58-63%.
  - Fixed or unsupervised conv features plus the existing rule: 65-72%.
  - Trained conv with DFA or OPZO-style rule: 75-86%, less if Bernoulli rate input is kept.

### Gaps
- No primary-source FC SNN trained with BPTT to convergence on CIFAR-10 was found. The NeuroTrain value is limited by 20 epochs. This is the largest hole, since it prevents separating the cost of spiking from the cost of the rule. It would be easy for the team to measure directly with BPTT on the same 512-unit network.
- No FC SNN with heavy augmentation or a local-receptive-field topology was found.

## What accuracy do the same families reach in non-spiking networks, for an upper-bound comparison?

### Takeaway
Non-spiking EP and predictive coding match BP (about 93% on CIFAR-10, about 71-72% on CIFAR-100), but they rely on symmetric weights or relaxation. Random-feedback families sit far lower, at about 71-74% conv in their original papers, and purely forward methods at about 80-84%.

### Cited Findings

| Family | Method (date) | CIFAR-10 | CIFAR-100 | Architecture | BP on same net | Notes for the guard |
|---|---|---|---|---|---|---|
| FA | [Frenkel](https://arxiv.org/abs/1909.01311) (2019, row inferred) | 71.84 | Not reported | Small conv | 74.73 | Random feedback, layered backward path |
| FA | [Nøkland](https://arxiv.org/abs/1609.01596) (2016) | 72.9 | 39.5 | Conv | 77.5 / 48.3 | Same |
| DFA | [Nøkland](https://arxiv.org/abs/1609.01596) | 73.1 | 41.0 | Conv | 77.5 / 48.3 | Direct random feedback; 3x1000+dropout MLP gives 57.1 / 26.9 |
| DFA | [Frenkel](https://arxiv.org/abs/1909.01311) (row inferred) | 70.51 trained conv; 71.54 random conv | Not reported | Small conv | 74.73 | |
| DFA variants | [Han et al.](https://arxiv.org/abs/2006.12830) (Jun 2020, table misaligned) | About 78 VGG-16; about 90 with group convolutions | Not reported | VGG-16 / ResNets | About 92.7 | Conv-specific DFA redesign; BP hybrids go higher |
| DRTP | [Frenkel](https://arxiv.org/abs/1909.01311) (row inferred) | 65.61 trained conv; 68.96 random conv; 48.13 FC | Not reported | Small conv, FC1-1000 | 74.73, 54.99 | No feedback path, updates from labels only |
| FF | [Hinton](https://arxiv.org/abs/2212.13345) (Dec 2022) | 59 | Not reported | Local RF, no weight sharing | 63 | Local objective per layer |
| FF | [CwComp, reimplemented in FFGAF](https://arxiv.org/abs/2507.23643) | 75.28 | Not reported | CNN | n/a | Secondary |
| FF | [Trifecta](https://arxiv.org/abs/2311.18130) (Nov 2023) | 83.51 at long training | Not reported | Deep CNN | Not noted | Layer-local gradient |
| FF | [SCFF](https://arxiv.org/abs/2409.11593) (Sep 2024) | 80.75 ± 0.12 | Not reported | Conv, linear classifier on features | Fig. 3 | Unsupervised forward-only layers |
| Hebbian | [SoftHebb](https://arxiv.org/abs/2209.11883) (ICLR 2023) | 80.3 | Not reported | Multilayer conv plus linear classifier | n/a | Local plasticity, weight-transport free per the authors |
| EP | [Laborieux](https://arxiv.org/abs/2006.03824) (2020) | 88.32 symmetric; 86.85 with KP-updated asymmetric weights | Not reported | ConvNet | BPTT 88.88 | KP-VF is directly relevant: KP restored most accuracy where plain asymmetric gave 24.53 |
| EP | [Holomorphic EP](https://arxiv.org/abs/2209.00530) (Sep 2022) | 88.6 ± 0.2 (validation) | 61.6 ± 0.1 (validation) | Conv | 88.3 / 62.0 | Exact gradients through oscillations; also ImageNet 32x32, 36.5 top-1 |
| EP | [Hopfield-ResNet13](https://arxiv.org/abs/2509.26003) (Sep 2025) | 93.92 | 71.05 | ResNet-13 style, ReLU6 | 93.78 / 75.12 | Rate-based, non-spiking as far as stated |
| PC | [Pinchetti](https://arxiv.org/abs/2407.01163) (ICLR 2025) | 89.47 (CN, VGG-5) | 67.19 (CN, VGG-5) | VGG-5 | 89.43 / 66.28 | Accuracy falls with depth |
| PC | [Qi et al.](https://arxiv.org/abs/2506.23800) (Jun 2025) | 93.27 (VGG-10) | 72.02 (VGG-10) | VGG-10 | 92.68 / 71.25 | Spiking precision is a name for a precision rule here, not spiking neurons. ResNet-18 reaches 91.93 / 70.90 (PC + Spiking + Forward) vs BP 93.13 / 71.69 |
| SNN baseline | [BPTT on ResNet-18/19](https://arxiv.org/abs/2506.01117), T=4 | 95.12 | 78.83 | Spiking conv | n/a | Reference ceiling for conv SNNs |

Spiking versus non-spiking gaps for the same family:

| Family | Spiking | Non-spiking | Gap (CIFAR-10) |
|---|---|---|---|
| FF | 54.03 MLP / 75.64 conv | 59 local RF / 83.51 conv | About 5 / about 8 |
| EP | 81.33 | 93.92 | About 12.6 (different depth) |
| PC | 65.6 (secondary) | 93.27 | About 28 (different depth) |
| DFA | 79.90 | 73.1 original, about 90 redesigned | Not comparable: networks differ, spiking baseline is deeper with modern training |

### Inferences
- Upper bounds differ by family. EP and PC are near BP but need symmetric weights or iterative relaxation, which may not fit the three-factor update. Their numbers should not be read as reachable with random feedback.
- Kolen-Pollack has a useful result in the EP literature: on Laborieux's ConvNet it pulled asymmetric EP from 24.53% back to 86.85%. That indicates KP-type weight learning can substitute for tied weights at this scale, though in a non-spiking EP setting. No spiking evidence was found.
- Older DFA figures (about 73%) probably understate what's reachable, since spiking DFA in a 2024 paper at 79.90 already beats them. Modern normalization and training likely account for this.

### Gaps
- Layer-local-loss non-spiking references (Nøkland and Eidnes, InfoPro, AugLocal) were not retrieved, so no number is given for that family.
- Non-spiking KP or weight-mirror CIFAR numbers were not found. [Akrout et al.](https://arxiv.org/abs/1904.05391) has no CIFAR results.
- No non-spiking result for e-prop-style rules on CIFAR was found, because e-prop is not normally defined there.
