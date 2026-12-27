# Architecture changes that could lift a local-rule SNN past the fully connected ceiling on CIFAR-10/100

Scope: architecture only, sources through November 2026. Accuracy tables across learning-rule families are covered elsewhere. Unless a finding says "search snippet", the numbers were read from the paper's own text (arXiv PDF or ar5iv HTML). The accuracy, error and parameter figures under "Cited Findings" are reported values. Everything under "Inferences" is my reasoning, including all calculations for the team's network.

Team system assumed: LIF MLP 3072-512-10, T=25, CIFAR-10 about 53-54%, Kolen-Pollack (KP) or fixed random feedback with three-factor updates, no autograd backward pass in the learning rule, BPTT-trained SNN of the same architecture as baseline, width ceiling near 55%.

## Objective: which architecture change could lift the system past the ceiling?

### Takeaway
The best candidate is a shallow spiking convolutional network (shared kernels, stride 2) where each layer gets its own fixed random projection to the labels, as in TESS, applied identically to the BPTT baseline. TESS is the only result found that reaches BPTT parity on CIFAR in a spiking VGG with no backward pass between layers. It also uses the same ingredients the team already has (three-factor update, fixed random matrix). A frozen convolutional front end feeding the existing MLP is the best low-risk control. A trained conv stack driven only by global DFA or fixed random feedback is the option to avoid.

### Cited Findings
- TESS (arXiv Feb 2025), spiking VGG-9, T=6, fully local in space and time: CIFAR-10 92.55 +/- 0.16% vs its own BPTT baseline 92.55 +/- 0.06%; CIFAR-100 70.00 +/- 0.34% vs BPTT 69.28 +/- 0.37% — [Apolinario et al.](https://arxiv.org/abs/2502.01837)
- TESS's per-layer error is m = B^T(f(B o) - y): a layer's output is projected to class space by a fixed matrix B, compared with the target, and sent back by the transpose of B. No inter-layer backward pass is involved — [Apolinario et al.](https://arxiv.org/abs/2502.01837)
- OPZO paper (arXiv Jul 2024), 5-layer spiking conv net, T=6, online training. CIFAR-10: spatial BP 89.99%, DFA 79.90%, DFA with "LL" 82.38%. CIFAR-100: spatial BP 64.82%, DFA 49.50%, DFA with "LL" about 54.7% (the last figure was cut off in my extraction) — [Xiao et al.](https://arxiv.org/abs/2407.12516)
- BlocTrain (Frontiers in Neuroscience, 2021), block-wise local losses in deep SNNs: 86.4% on CIFAR-10 (search snippet; configuration not read) — [Srinivasan and Roy](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2021.603433/pdf)
- Spiking fully connected local learning sits where the team is. Forward-Forward SNN 3072-2000-2000 reaches 54.03% on CIFAR-10 (Scientific Reports, 2026; search snippet) — [Backpropagation-free SNNs with FF](https://www.nature.com/articles/s41598-026-41671-4)

### Inferences
- Ranked order for the team:
  1. Conv plus per-layer random-projection error (TESS-style). Most evidence, and it fits the no-backward-pass rule.
  2. Conv plus KP with layer-by-layer feedback. Strong ANN evidence on ImageNet, but I found no spiking CIFAR result.
  3. Frozen data-derived conv front end plus the existing MLP. Keeps the comparison cleanest, with the lowest accuracy upside of the three.
  4. Locally connected layers. Costs far more memory, and loses accuracy even under BP.
  5. Conv plus global DFA. Roughly 80% has been reported in a spiking net, but conv layers may be doing little learning, and depth makes it worse.
- TESS's 92.55% should not be taken as the expected number for the team. It uses VGG-9, Adam, 200 epochs, augmentation including cutout, and T=6 rather than T=25. I did not confirm its input coding, normalization, or whether its spike rates match a rate-coded regime. A plausible team result is well above the FC ceiling but below TESS. This is a judgement call, not a measurement.
- The first experiment should be two conv layers plus readout on both sides, with a frozen-conv control. If the frozen control matches the trained net, the conv layers have not actually learned.

### Gaps
- No source tests KP or sign-symmetry in a convolutional SNN on CIFAR, so option 2's spiking performance is unknown.
- No independent replication of the TESS numbers was found.

## Does weight transport / feedback alignment break convolution?

### Takeaway
Yes for fixed random feedback, especially global DFA, and increasingly so with depth. Measured alignment in early conv layers is near zero, and there is a theoretical reason. No for feedback that adapts or copies sign: KP, weight mirrors and sign-symmetry train ResNets on ImageNet with shared weights. Refinetti et al. give a proof-style argument, not a measurement, and it does not cover learned feedback.

### Cited Findings
- **Bartunov et al. (arXiv Jul 2018, NeurIPS 2018).** Compared FC vs locally connected (LC) networks; no FA or target-propagation variant was run with weight sharing, and only BP used a ConvNet. CIFAR test error: BP FC 41.32, BP LC 32.41, BP Conv 31.87; FA FC 41.97, FA LC 37.44; DFA FC 47.80, DFA LC 44.41. ImageNet top-1 error: BP LC 71.43, BP Conv 63.93, FA LC 93.08. The PDF text layer shifts the row labels by one line; I realigned them using the row count and the ar5iv rendering — [Bartunov et al.](https://arxiv.org/abs/1807.04587)
- **Moskovitz et al. (arXiv Dec 2018).** Weight-shared conv nets, top-1 test error. CIFAR-10 LeNet-style: BP 17.2, FA 26.6, sign-concordant uSF 17.6-17.7, DFA 28.6, dense FA 16.9. CIFAR-10 all-conv (9 conv layers): BP 11.0, FA 35.6, uSF with strict normalization 12.6. FA got worse with depth while BP got better. Reported obstacles: gradient vanishing or explosion from fixed feedback norms, and failure of alignment in lower layers. The update copies forward weight signs, so it requires agreement of sign but not magnitude — [Moskovitz et al.](https://arxiv.org/abs/1812.06488)
- **Launay et al. (arXiv Jun 2019).** CIFAR-10 with DFA: FC 3x800 test 46.46% with layer cosine alignment 0.79, 0.87, 0.64. CNN with 3 conv layers plus a one-layer classifier: test 62.65% with alignment 0.02, 0.15, 0.59, 1.0 (classifier). VGG-16: BP 60% on CIFAR-100 and 75.2% on ImageNet, DFA 1% and 0.7%. The authors state most CNN performance comes from the classifier and DFA is not actually training the conv layers; the filters looked random. A narrow-layer experiment showed a bottleneck, and they hypothesize conv layers act as bottlenecks. The bottleneck link to convolution is a hypothesis — [Launay et al.](https://arxiv.org/abs/1906.04554)
- **Refinetti et al. (arXiv Nov 2020, ICML 2021).** Section 4.2, "Alignment is impossible for convolutional layers", is theoretical. A conv layer is a large block Toeplitz matrix, and weight alignment needs it to be proportional to F_l F_{l-1}^T, which this structure cannot satisfy for general feedback. Their experiments are FC MLPs only (MNIST and CIFAR-10); no conv net was measured. It explains why DFA alignment fails, not by how much accuracy drops — [Refinetti et al.](https://arxiv.org/abs/2011.12428)
- **Launay et al. (arXiv Jun 2020, NeurIPS 2020).** DFA does train graph convolutions and attention layers, so "the failure of DFA to train convolutions does not generalize". The same paper restates that DFA fails on classic 2D image conv layers and relies on transfer learning for image tasks — [Launay et al.](https://arxiv.org/abs/2006.12878)
- **Akrout et al. (arXiv Apr 2019, NeurIPS 2019).** ImageNet top-1 error on ResNet-18 / ResNet-50: BP 30.1 / 22.9, FA 97.4 / 98.9, sign-symmetry 39.2 / 33.8, weight mirrors 30.2 / 23.4, KP 29.2 / 23.9. Feedback weights had the same convolutional, weight-sharing structure as forward weights. Batch norm needed a small non-local transfer (one scalar per feedback neuron), which the authors say could be avoided with non-shared local connections — [Akrout et al.](https://arxiv.org/abs/1904.05391)
- **arXiv 2006.12830 (Jun 2020).** CIFAR-10 test accuracy: BP VGG-16 92.68, ResNet-18 92.74, ResNet-50 93.07. Original DFA VGG-16 77.78, ResNet-18 66.19, ResNet-50 71.92. Hybrid schemes reach about 88-92% only by reintroducing partial BP within modules — [Extension of DFA to convolutional and recurrent networks](https://arxiv.org/abs/2006.12830)
- **SSA (arXiv Oct 2025).** SmallConv on CIFAR-10 / CIFAR-100: BP 87.57 / 62.25, DFA 73.10 / 44.93, DRTP 68.96 / NA, PEPITA 56.34 / 27.56, SSA 86.21 / 60.72. SSA decomposes weights and adds local alignment losses — [Feedback Alignment Meets Low-Rank Manifolds](https://arxiv.org/abs/2510.25594)
- **Rank collapse (arXiv Jun 2026).** FA occurs in MLPs and very shallow CNNs but scales poorly. FA errors have much lower effective rank than BP; Muon or hidden activity normalization added 9 points on CIFAR-100 with ResNet-18 — [Overcoming Rank Collapse in FA](https://arxiv.org/abs/2606.11123)
- **Depth utility audit (arXiv Jun 2026).** On a ResMLP (d=256, L=4), FA's trained depth failed to beat frozen random blocks on CIFAR-100 (-4.5 pp), and DFA failed all three diagnostics. Thresholds were calibrated on residual architectures, so this is not a conv measurement — [What Accuracy and Gradient Cosine Miss](https://arxiv.org/abs/2606.21126)
- **Product feedback alignment (arXiv May 2024).** ImageNet ResNet-18: BP 69.69, sign-symmetry 64.63, PFA 68.46, PFA-o 69.30. It uses an extra neuron population instead of copying weights — [Li and Benna](https://arxiv.org/abs/2405.20594)
- **Spiking evidence.** OPZO's DFA spiking conv numbers are above. A 2020 convolutional SNN with label-driven reward propagation reached 57.08% on CIFAR-10 (search snippet) — [BRP](https://arxiv.org/abs/2010.04434)

### Inferences
- Three separate failure modes are often merged: (a) weight transport itself, (b) conv structure blocking alignment, (c) depth causing norm and rank problems. FC vs LC in Bartunov (FA improves from 41.97 to 37.44) shows FA can use locality. The ImageNet collapse shows this does not carry to harder tasks.
- Refinetti's constraint assumes fixed feedback. KP feedback changes during training toward the forward weights, so that argument should not apply to it. Akrout's ImageNet result is consistent with this, but I did not find a paper stating it directly.
- The roughly 80% spiking DFA result does not contradict Launay. A shallow net with trained top layers on near-random filters could reach this range, since random conv features alone reach about 79% on CIFAR-10 in the ANN literature. Whether OPZO's lower conv layers learned was not measured in what I read.
- The team's KP condition is better placed than its random-feedback condition. Expect these two to diverge sharply once convolution is added.

### Gaps
- Xiao et al. (2018) and Liao et al. (2016) on sign-symmetry at scale were not read directly.
- No source measures gradient alignment per layer in a convolutional SNN.

## What works instead?

### Takeaway
Block or layer-local losses have the strongest numbers, in both ANNs and SNNs. Adaptive or sign-based feedback works in ANNs. LC layers without weight sharing lose accuracy even under BP, and the team's constraint does not require them. Frozen front ends work but move the learning problem elsewhere.

### Cited Findings
- **Block-local losses, ANN.** Nøkland and Eidnes (ICML 2019), CIFAR-10 test error: VGG8B global BP 5.99, local predsim 5.58; VGG11B(3x) global 5.02, predsim 3.97, with cutout 3.60. No backprop at all (random target projection of size 128): VGG8B predsim-bpf 9.02, VGG8B(2x) 7.80. CIFAR-100: VGG8B global 26.2, predsim 24.1; VGG11B(3x) global 23.7, predsim 20.1. MLP 3x3000 on CIFAR-10: global 33.6, predsim 30.9. Local loss gradients stopped after each hidden layer. Secondary sites disagree on which figure is the headline; these come from Tables 4-6 of the paper — [Nøkland and Eidnes](https://arxiv.org/abs/1901.06656)
- **Block-local losses, SNN.** TESS, OPZO "LL" and BlocTrain numbers are in the first section. DECOLLE (2018) used fixed random projections to local classifiers in a three-layer conv SNN, on event data; the authors note BPTT is impractical for that conv net because of memory — [Kaiser et al.](https://arxiv.org/abs/1811.10766)
- **DSL (Trans. Cybernetics).** Each layer is optimized with an auxiliary classifier. The authors claim it scales to large networks; I could not obtain its CIFAR number — [Deep Spike Learning with Local Classifiers](https://astro.paperswithcode.com/paper/deep-spike-learning-with-local-classifiers)
- **Local Tandem Learning (NeurIPS 2022).** Each SNN layer mimics a pretrained ANN teacher, reaching comparable accuracy on CIFAR-10/100 and Tiny ImageNet (search snippet) — [Yang et al.](https://arxiv.org/abs/2210.04532)
- **LC without sharing.** Pogodin et al. (NeurIPS 2021), BP-trained, CIFAR-10 / CIFAR-100 top-1: Conv 88.3 / 59.2, LC 80.9 / 49.8, LC with 16 translated repeats 85.0 / 55.9, LC with sleep-phase sharing every batch 87.4 / 58.7, every 100 batches 82.0 / 52.8. ImageNet: Conv 63.5, LC 46.7, LC with sleep sharing 61.7 — [Pogodin et al.](https://arxiv.org/abs/2106.13031)
- **Bartunov's LC result** (BP LC 32.41 vs BP Conv 31.87 on CIFAR error) shows a much smaller LC penalty. That paper reduced LC channels to fit memory on ImageNet and notes this may hurt — [Bartunov et al.](https://arxiv.org/abs/1807.04587)
- **Sign-symmetry and KP in conv layers.** See the previous section. uSF reaches near BP on CIFAR-10; KP matches BP on ImageNet. Both use shared-weight feedback paths — [Moskovitz et al.](https://arxiv.org/abs/1812.06488), [Akrout et al.](https://arxiv.org/abs/1904.05391)
- **Hebbian conv.** SoftHebb (ICLR 2023) reaches 80.3% on CIFAR-10 with up to five hidden layers and a linear classifier, with no feedback or error signal — [Journé et al.](https://arxiv.org/abs/2209.11883)
- **On-chip convolutional STDP.** MONETA reports about 77.8% on CIFAR-10 with a hybrid conv SNN (search snippet; "hybrid" details not read) — [MONETA](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9037635/)
- **Pretrained then frozen.** A self-supervised spiking ResNet-34 reached about 85.6% on CIFAR-10 with a linear classifier on frozen features (search snippet) — [arXiv 2511.18542](https://arxiv.org/pdf/2511.18542). Loihi work freezes an off-chip pretrained conv net and learns only the final layer on chip, on gestures rather than CIFAR — [arXiv 2008.01151](https://arxiv.org/pdf/2008.01151)
- **FC is not inherently capped at 55%.** With heavy augmentation an FC Z-Lin network reached 78.62% on CIFAR-10 — [Lin et al.](https://arxiv.org/abs/1511.02580); beta-lasso training reached 85.19% on CIFAR-10 and 59.56% on CIFAR-100 by learning local connectivity — [Neyshabur](https://arxiv.org/abs/2007.13657)

### Inferences
- The team's constraint is "no autograd backward pass in the learning rule", not "no weight sharing". Shared kernels are allowed, so LC's main justification (biological realism) does not apply unless the paper claims it.
- Local losses avoid the alignment problem instead of solving it: each layer's error comes from its own class projection, so a conv layer does not need to align with a distant feedback matrix. This is why the Refinetti and Launay obstacles do not transfer to TESS-style layers.
- Nøkland's "pred" loss in its standard form uses backprop inside the layer. The team's analogue must be the fixed-B form, which matches their constraint.
- The 55% ceiling is partly an FC plus shallow plus regularization effect. Before crediting convolution for the whole gain, run an augmentation-only FC control. I did not check what augmentation the team uses.
- Shallow spiking conv nets may need fewer epochs and less tuning than deep ones. No source tests a 2-layer version of TESS, so this needs a run.

### Gaps
- The DSL CIFAR figure was not obtained.
- No spiking LC result on CIFAR was found. The nearest is Illing et al. (next section).
- Patch-based encoders in the self-supervised sense (for example Greedy InfoMax) were not reviewed. Their reported results were not retrieved here.

## What accuracy does a fixed random conv layer plus a trained readout reach?

### Takeaway
On ANNs: about 79% with purely random filters, about 80-87% with sampled data patches, about 80% for a scattering transform with a simple classifier, and 88.5% with a trained 1-hidden-layer CNN classifier on top of the patches. No directly comparable spiking result on CIFAR-10 was found. The single closest result, a shallow rate model with localized random filters and no pooling, reaches only 52-56%, which is exactly where the team already is.

### Cited Findings
- Coates, Lee and Ng (AISTATS 2011): 79.6% on CIFAR-10 with a single feature layer. Large numbers of features and dense extraction were critical; the best encoder used K-means — [Coates et al.](https://proceedings.mlr.press/v15/coates11a.html)
- Thiry et al. (ICLR 2021): 81.5% with 6k patches (Coates and Ng 2011), 85.6% with 200k patches (Recht et al. 2019), about 86.7-86.9% for SimplePatch linear classifier with 10k-60k patches, 88.5% with a 1-hidden-layer CNN classifier on top. Replacing patches with Gaussian white noise drops accuracy by 8.1 points, giving about 78.6%. Table row alignment in the PDF extraction is imperfect; the 8.1-point drop is stated in the text — [Thiry et al.](https://arxiv.org/abs/2101.07528)
- Scattering on CIFAR-10: about 80% (Oyallon and Mallat 2015, as cited by Thiry) — [Thiry et al.](https://arxiv.org/abs/2101.07528). A scattering front end plus a trained ResNet reaches 93.1% (search snippet), but that trains a deep network and is not a readout-only result — [Oyallon et al.](https://arxiv.org/abs/1703.08961)
- Launay's DFA CNN (62.65%) is close to a trained classifier over random-like filters, with three narrow conv layers — [Launay et al.](https://arxiv.org/abs/1906.04554)
- Illing et al. (arXiv May 2019): CIFAR-10 rate networks with 5000 hidden neurons and receptive field size 10: perceptron 41.1, localized random projection 52.0, localized random Gabor 55.6, localized BP 58.3. Table 3 reports spiking results for MNIST only (98.2 and 98.6). Unsupervised learning did not beat fixed random projections for large hidden layers — [Illing et al.](https://arxiv.org/abs/1905.04101)
- Random Feature SNNs (arXiv Oct 2025): fully connected S-SWIM; datasets found were time series plus MNIST-class data, no CIFAR-10 in the part I read — [Random Feature SNNs](https://arxiv.org/abs/2510.01012)

### Inferences
- The gap between Illing (52-56%) and Coates (about 80%) comes from pipeline choices: whitening, data-sampled filters, dense extraction, nonlinear encoding, spatial pooling, and a feature dimension in the thousands to hundreds of thousands. Random local connections alone will not lift the team's accuracy.
- Using this front end in an SNN has an unresolved encoding step. Rate-coding analog features at T=25 adds quantization noise, and high-dimensional features multiply input events. Expect a spiking version to land below the ANN numbers. The loss is unknown.
- If a front end is used, sampled whitened patches are worth about 8 points over random noise in ANNs. A team can derive them without labels or a backward pass.

### Gaps
- No reliable CIFAR-10 accuracy was found for a spiking network with fixed random conv filters and a trained spiking readout.
- No reliable reservoir or liquid state machine result on CIFAR-10 was found; the only hit was a student thesis without a visible number.
- STDP conv CIFAR-10 results (for example Falez et al.) did not surface in searches and are not reported here.

## Implementation cost, memory and SynOp/energy effect of LC vs convolution

### Takeaway
LC and conv have identical connectivity, so identical SynOps for equal spike counts. They differ in weight storage: about 33 times for the example network below. Convolution cuts input SynOps but sharply raises hidden neuron count, and the repo's "own spikes" metric would rise about 900-fold at equal firing rate. The metric needs fixing before any conv result is compared with the MLP.

### Cited Findings
- Weight sharing reduces parameters, memory and communication; an LC layer has many more trainable parameters than a convolution with the same specification — [Bartunov et al.](https://arxiv.org/abs/1807.04587). Convolutional networks use much less memory and run faster than LC (no counts given) — [Pogodin et al.](https://arxiv.org/abs/2106.13031)
- Lemaire et al. (Oct 2022) count synaptic operations, memory accesses and addressing. Spiking convolution accumulates per input spike over kernel size times output channels, plus per-neuron leak each timestep. Energy values for 45 nm: 0.1 pJ for a 32-bit add, 3.1 pJ for a multiply, and SRAM reads of 10 pJ (8 kB), 20 pJ (32 kB), 100 pJ (1 MB) — [Lemaire et al.](https://arxiv.org/abs/2210.13107)
- SNNs fetch each weight T times the spike rate, whereas ANNs fetch once per activation, so memory movement can dominate on dataflow hardware — [arXiv 2409.08290](https://arxiv.org/pdf/2409.08290v3)
- Loihi, TrueNorth and DynapCNN support convolution by a weight-sharing mechanism, and most active power goes to synaptic operations — [Sorbaro et al.](https://arxiv.org/abs/1912.01268)
- Learning state: BPTT memory scales as T times neurons per layer, and S-TLLR-type traces as 2 times neurons. TESS Table III gives credit-assignment MACs of 3,623.90 million (BPTT) vs 5.48 million (TESS) on CIFAR-10, and 3,624.18 million vs 17.64 million on CIFAR-100. The abstract states 205-661 times fewer MACs and 3-10 times lower memory. These are equation estimates at batch size 1, not hardware or GPU measurements — [Apolinario et al.](https://arxiv.org/abs/2502.01837)
- For conv DFA, a feedback matrix has shape (C x H x W, output classes) — [SDFA, arXiv 2507.15603](https://arxiv.org/abs/2507.15603)
- Repo: `synaptic_operations` in `neuron-games/src/neuron_games/eval.py` uses `layer.fc.out_features` for fan-out, so it assumes FC layers. `neuron-games/docs/EXPERIMENTS.md` scores energy as GPU training energy plus SynOps from the network's own spikes, on the grounds that input-spike operations are identical for every model — local repository files, read directly.

### Inferences
All figures below are my calculations for an example network, not published values. Example: conv 3→64 (3x3, stride 2), conv 64→128 (3x3, stride 2), readout 10.

| Item | Current MLP | Conv (shared) | LC (no sharing) |
|---|---|---|---|
| Forward weights | 1.58M | 157k | 5.24M |
| Hidden LIF neurons | 512 | 24,576 | 24,576 |
| Input fan-out per spike | 512 | 144 | 144 |
| First hidden fan-out per spike | 10 | 288 | 288 |
| KP feedback weights (CIFAR-10) | 1.58M | 157k | 5.24M |
| Per-layer fixed B, 10 outputs | not used | 246k | 246k |
| Fixed B entries on CIFAR-100 | not used | 2.46M | 2.46M |

- Shared conv is 33 times smaller than LC (157k vs 5.24M). A conv net is also 10 times smaller than the current MLP; LC is 3.3 times larger. Edge effects are ignored.
- Under the Lemaire memory figures, LC's weight store (about 21 MB at 32-bit, 5 MB at 8-bit) sits beyond the top 1 MB tier, while the conv store (about 630 kB at 32-bit, 157 kB at 8-bit) sits below it. So LC's per-read cost should be higher, but the 1 MB tier is the largest one Lemaire gives, and extrapolating past it is unsupported. Exact values depend on the memory design, and a SynOp-only model would show no difference at all.
- At the same per-neuron firing rate r and T=25, own-spike SynOps go from 128,000r to about 120M r, a factor of about 940. The MLP's own-spike count is tiny only because its hidden layer fans out to 10 neurons, while most of its real cost sits in the excluded input-layer SynOps.
- Illustration assuming mean spike probability 0.5 per input per timestep: input events are about 38,400, giving input SynOps of about 19.7M for the MLP and 5.5M for the conv net. With r=0.1, the MLP total is about 19.7M and the conv total about 17.5M, so totals are comparable. Excluding input SynOps would misreport this as a 1000-fold worsening. The conv net's total should be reported with input SynOps included.
- Neuron-count growth favors the local rule on training cost. BPTT's stored state goes from 12,800 to 614,400 values per image at T=25 (a factor of 48) before gradients are counted, while a trace-based rule stores about 2 values per neuron. So the training GPU energy lead may widen with convolution. This needs measuring; TESS's ratios are not GPU energy.
- Neuron leak updates per timestep also scale with the 48-fold neuron count, and this cost is missing from a SynOp-only model. It is the main hidden cost of convolution in software simulation.
- On CIFAR-100, the 100-output B matrices become the largest item in a conv net. A low-dimensional random target projection, as in Nøkland's size-128 projection, or pooled features before B, should reduce this.

### Gaps
- I found no source on how Loihi implements convolutional connection sharing internally or how it changes memory-fetch counts.
- No published energy comparison of LC vs conv in SNNs was found. The statements here are derived from counts.

## Which options keep the SNN-vs-SNN comparison with BPTT fair, and which change the question?

### Takeaway
The comparison stays fair if the architecture is identical on both sides, both sides train the same layers, and accuracy targets are reachable by both. Conv with local loss, conv with KP, LC and a frozen front end with a hidden MLP all pass. A frozen front end with a linear readout does not, because it removes credit assignment. Teacher-based methods and ANN-to-SNN conversion also change the question.

### Cited Findings
- TESS reports its local rule against a BPTT baseline in the same VGG-9 with the same T, with results near parity — [Apolinario et al.](https://arxiv.org/abs/2502.01837). OPZO reports DFA and spatial BP in the same 5-layer net, where DFA trails by about 10 points on CIFAR-10 and about 15 on CIFAR-100 — [Xiao et al.](https://arxiv.org/abs/2407.12516)
- Local Tandem Learning needs a pretrained ANN teacher — [Yang et al.](https://arxiv.org/abs/2210.04532). Sign-based feedback needs sign transport, which Launay et al. class as a form of weight transport — [Launay et al.](https://arxiv.org/abs/2006.12878)
- Launay reports that DFA does not train conv layers while the classifier does, so a claimed conv gain may belong to the classifier — [Launay et al.](https://arxiv.org/abs/1906.04554). Comparing against frozen random blocks is a direct test for whether trained depth does anything — [What Accuracy and Gradient Cosine Miss](https://arxiv.org/abs/2606.21126)

### Inferences

| Option | BPTT side | Fair? | What it does to the paper's claim |
|---|---|---|---|
| Trained conv + layer-local random projection | Same conv, full BPTT | Yes | Still "local rule vs BPTT". Accuracy gap may be small; training energy lead may widen. Rule changes from global feedback to per-layer feedback, so it must be declared as a rule change, not only an architecture change. |
| Trained conv + KP | Same conv, full BPTT | Yes | Cleanest continuity with the current rule. Risk of a larger accuracy gap. |
| Trained conv + fixed random/DFA | Same conv, full BPTT | Yes, but likely bad | Gap probably widens as BPTT gains far more from convolution. |
| LC + any rule | Same LC, full BPTT | Yes | Costly. BPTT on LC needs heavy memory, which may not be practical. |
| Frozen front end + 1-hidden-layer MLP | Same frozen front end + same MLP | Yes | Keeps today's question on better inputs. Common forward cost shrinks the relative energy lead unless features are cached. |
| Frozen front end + linear readout | Same | No | Last-layer updates are local for both, so nothing remains to compare. |
| Trained block-local conv vs end-to-end BPTT at a shared accuracy target | Same | Yes, if the target is reachable | Most useful format for an energy claim. |
| Teacher-based (LTL) or ANN-to-SNN conversion | Different pipeline | No | Adds a backward pass offline, so "no backprop" no longer holds overall. |
| Pretrained BPTT front end, then frozen | Same | Partly | Backward pass cost has moved to pretraining; must be disclosed, and its energy charged to both or excluded on both. |

- Frozen front-end SynOps must be counted the same way on both sides. If they are treated as "input", the repo's assumption that input operations are identical still holds. If they are counted as network spikes, both sides rise equally.
- Energy needs to be compared at equal accuracy or reported across an accuracy-energy curve, because convolution moves both axes at once. A larger accuracy gap with a larger energy lead is not automatically a win.
- A change that widens the accuracy lead for BPTT, as global DFA likely does, could turn the claim into "cheaper but worse". The team should decide in advance what accuracy gap it will accept.
- Report an MLP-only row alongside any conv row, so the conv gain and the rule effect can be separated.

### Gaps
- No paper reports measured GPU training energy for a local-rule conv SNN against BPTT in the same architecture. TESS gives equation-based MAC counts only.
- Whether a frozen front end can be cached with stochastic rate-coded input was not established. Exact caching seems impossible if encoding is resampled every epoch.
