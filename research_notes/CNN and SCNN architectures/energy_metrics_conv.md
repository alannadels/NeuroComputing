# Energy and efficiency metrics for spiking CNNs vs CNNs, and architecture choices that favor a local rule over BPTT

Scope note: Each item is labelled **[measured]** (wall-clock, GPU memory, or hardware measurement), **[estimate]** (analytical op counts times energy constants), or **[inference]** (my reasoning, not stated by the source). Sources fetched this session are linked. A few items are marked "(not fetched this session)". Those come from well-known prior knowledge, and the report writer should verify them before quoting.

## Q1. How SNN papers count SOPs/ACs/MACs for conv layers, how they treat the first layer, and the standard energy constants and their critics

### Takeaway
The de facto convention (Spikformer and many later papers, also the syops-counter tool) is SOPs(l) = firing rate of the layer's *input* x T x FLOPs(l). FLOPs(l) is the dense MAC count of the conv, Cout*Cin*k*k*Hout*Wout, so the effective fan-out per input spike is Cout*k*k, minus border truncation. With direct (analog) input, the first conv layer is charged as MACs at 4.6 pJ and all later layers as ACs at 0.9 pJ (45 nm, Horowitz 2014). Hardware-aware studies say this ignores memory/data movement, neuron-update cost and per-timestep weight re-fetch. Under those costs SNNs beat well-optimized (quantized, sparse) ANNs only at very low spike rates and small T.

### Cited Findings
- Spikformer appendix: SOPs(l) = fr x T x FLOPs(l). The first layer, which encodes static RGB images into spikes, is charged at E_MAC = 4.6 pJ, and the SOPs of all later Conv/FC/attention layers are summed and charged at E_AC = 0.9 pJ (45 nm) **[estimate method]** — [Spikformer, Zhou et al., ICLR 2023](https://arxiv.org/pdf/2209.15425)
- Spike-driven Transformer V2 and SpikeBERT reuse SOPs(l) = T x gamma x FLOPs(l), with gamma the firing rate of the layer's input spike train. Spike-driven V2 explicitly says "this theoretical estimation is just to facilitate the qualitative energy analysis" and is not a hardware measurement — [Spike-driven Transformer V2](https://arxiv.org/pdf/2404.03663); [SpikeBERT](https://arxiv.org/pdf/2308.15122)
- Variant: SpikeDecoder counts operations from actual nonzero spike counts instead of multiplying the mean firing rate by dense FLOPs. It notes this differs from Spikformer's approach — [SpikeDecoder](https://arxiv.org/pdf/2606.12287)
- syops-counter (built on ptflops) reports ACs (operations driven by spike inputs) and MACs (driven by non-spike inputs), estimated from the input fire rate over a DataLoader, with AC = 0.9 pJ and MAC = 4.6 pJ at 45 nm. Caveats: `torch.nn.functional.*` ops are not counted, BN can be excluded via `ignore_modules`, and the tool is "still under construction" — [syops-counter GitHub](https://github.com/iCGY96/syops-counter)
- Horowitz, "Computing's energy problem", ISSCC 2014 (not fetched this session). 45 nm figures: 32-bit FP add about 0.9 pJ, 32-bit FP mult about 3.7 pJ (so FP MAC about 4.6 pJ), 32-bit int add about 0.1 pJ, 32-bit int mult about 3.1 pJ, 8 kB SRAM 64-bit read about 10 pJ, DRAM access in the hundreds of pJ to about 1.3-2.6 nJ per 64 bits. Memory access dominates arithmetic by 1-3 orders of magnitude — [Horowitz ISSCC 2014, DOI](https://doi.org/10.1109/ISSCC.2014.6757323)
- Lemaire et al. 2022 (Lemaire, Cordone, Castagnetti, Novac, Courtois, Miramond) propose a hardware-agnostic analytical metric that covers synaptic ops plus memory accesses (weights, membrane potentials) and works on static, dynamic and event data. Their SNNs come out "6 to 8 times more efficient" than FNN counterparts. They also note that few works have proven SNN low-power claims — [arXiv 2210.13107](https://arxiv.org/abs/2210.13107). Later work adopts their model with addition, multiplication and memory-access costs at 45 nm — [search summary pointing to arXiv 2409.08290](https://arxiv.org/pdf/2409.08290)
- Dampfhoffer et al. 2023, "Are SNNs really more energy-efficient than ANNs? An in-depth hardware-aware study" (IEEE TETCI). It compares digital ANN implementations (theoretical upper bound on ANN efficiency, Eyeriss case study) to event-based IF/LIF SNNs. Findings: simple IF beats LIF and continuous-synapse models, and SNNs match efficient ANNs only at very high sparsity, about **0.15 to 1.38 spikes per synapse per inference** **[estimate]** — [HAL record cea-03852141](https://hal-cea.archives-ouvertes.fr/cea-03852141v1). The full text was blocked by a bot-wall, so this comes from the abstract snippet.
- "Reconsidering the energy efficiency of SNNs" (arXiv 2409.08290) pairs each T-step SNN with a quantized "twin" ANN using ceil(log2(T+1))-bit activations and includes NoC data movement. The SNN reads weights about T x s_r times, while the QNN reads them once per nonzero activation. Simplified SNN-win condition: T*s_r <= k(1-gamma), with k = E_MAC/E_ACC and gamma = QNN activation sparsity. Breakeven spike rate for 8-bit weights, N_src = 4096: about 0.3 at T=1 and about 0.046 at T=7. Under typical neuromorphic settings the spike rate must stay below about 5-6.4% for T in [5,10], and the conclusion recommends T < 4 with rate below about 7%. VGG16/CIFAR-10: SNN wins only at T=3 (energy ratio 0.98) **[estimate]**. The thresholds differ slightly across sections of the paper — [arXiv 2409.08290v3](https://arxiv.org/html/2409.08290v3)
- Bhattacharjee, Yin, Moitra, Panda (2023): on the SATA (sparsity-aware systolic) and SpikeSim (analog crossbar) simulators, energy gains for recent SNN algorithms "differ significantly" from SOP-based estimates. The causes are repeated computation and data movement across timesteps, neuron-module overhead, and crossbar non-idealities — [arXiv 2309.03388](https://arxiv.org/abs/2309.03388)
- Höfflin and Wassner 2025: hardware-agnostic estimates give SNNs a consistent 50-60% advantage over CNNs. Hardware-aware estimates on classical architectures show no SNN win unless the memory-external ratio is Horowitz-like (1:100). SNNs need neuromorphic dataflow hardware to be competitive, and savings grow with input sparsity — [arXiv 2508.19654](https://arxiv.org/html/2508.19654v1)
- "Is Conventional SNN Really Efficient? A Perspective from Network Quantization": SNNs are often compared against unoptimized (FP32 dense) ANNs, which skews the comparison — [arXiv 2311.10802](https://arxiv.org/pdf/2311.10802)

### Inferences
- **Conv fan-out and borders [inference].** For stride s, padding p and kernel k, an interior input pixel feeds Cout*ceil(k/s)^2 output positions (Cout*k*k when s=1). Border pixels with 'same' padding feed fewer. The fr x FLOPs convention handles borders exactly, because FLOPs counts only real output positions. It assumes, though, that spikes are spread uniformly over space. Counting spikes x Cout*k*k overestimates border contributions by about (1 - (H-k+1)^2/H^2) for small maps, for example about 23% for a 4x4 map with k=3 and 'same' padding (my arithmetic). Our "spikes x fan-out" metric should therefore use exact per-position fan-out, or equivalently fr x dense conv MACs per layer.
- **Pooling and BN [inference].** Average pooling of spikes produces non-binary values, so the next layer does real MACs unless pooling sits after the next conv. Max-pool keeps outputs binary. BN folds into weights and threshold at inference, so it adds no ops, but some counters still count it.
- **Direct input [inference, consistent with Spikformer].** With direct (analog) encoding, layer 1 is a dense MAC conv repeated T times. Some papers compute it once if the input is static and the conv has no state, because identical inputs give an identical result every step. We should state which choice we make. With rate encoding, layer 1 becomes ACs, but the input spike count (pixels x T x rate) can be large. Our current "total adds = input events x first-layer fan-out" is the rate-coding version. For conv with direct input we should report first-layer MACs separately at 4.6 pJ, or better, report op counts and let readers pick constants.
- **Reporting recommendation [inference].** Report raw counts (layer-1 MACs, ACs, neuron updates = neurons x T, weight/state memory reads) in addition to pJ totals. Also report an "ANN twin" comparison against the same CNN with ReLU-sparsity-aware MACs, ideally 8-bit, not FP32 dense. Reviewers increasingly cite Dampfhoffer, Lemaire, 2409.08290 and Bhattacharjee to reject AC-only energy claims.

### Gaps
- Could not read the Dampfhoffer full text (bot-blocked). Exact per-layer energy breakdowns and their specific numeric critique of 0.9/4.6 pJ not verified.
- Could not confirm from the syops source code exactly how it handles first-layer and border effects (README only).
- Horowitz figures are quoted from prior knowledge, not re-fetched.

## Q2. Measured training memory and time of BPTT vs online/local rules on conv SNNs

### Takeaway
On conv SNNs, measured GPU memory for BPTT grows linearly with T. Online rules (OTTT, SLTT) stay flat at about the BPTT T=1 level, giving 2-3x savings at T=6 and more than 10x at T=30 (OTTT, VGG CIFAR-10), and 3-3.5x at T=6-20 for SLTT. Wall-clock savings are smaller and inconsistent: SLTT is 1.0-1.4x faster than BPTT. OTTT was 1.8-3.5x *slower* per epoch than SLTT. All these online rules had to replace BatchNorm with weight standardization, because temporal BN needs whole-sequence statistics.

### Cited Findings
- **OTTT [measured].** VGG (64C3-128C3-AP-256C3-256C3-AP-512C3-512C3-AP-512C3-512C3-GAP-FC), CIFAR-10, batch 128. BPTT GPU memory grows linearly from about 5 GB at T=2 to about 38 GB at T=30, while OTTT stays constant at about 4 GB (read from Fig. 2). At T=6, OTTT cuts memory 2-3x. Accuracy at T=6 is 93.52% (OTTT_A) vs 92.78% (BPTT, same sWS net). BN is replaced by scaled weight standardization (sWS) and NF-ResNet, because BN along time "intrinsically prevents online gradients." OTTT is shown to be a three-factor Hebbian rule: presynaptic trace x surrogate derivative x global error — [OTTT, Xiao et al., NeurIPS 2022, PDF](https://arxiv.org/pdf/2210.04195)
- **SLTT [measured]** on one V100, wall-clock for the full run (Table 1):
  - CIFAR-10, ResNet-18, T=6: BPTT 3.00 GB / 6.35 h / 94.60% vs SLTT 1.09 GB / 4.58 h / 94.59%
  - CIFAR-100: 3.00 GB / 6.39 h vs 1.12 GB / 4.68 h
  - ImageNet NF-ResNet-34, T=6: 28.41 GB / 73.8 h vs 8.47 GB / 66.9 h
  - DVS-Gesture VGG-11, T=20: 5.82 GB / 2.68 h vs 1.07 GB / 2.64 h
  - DVS-CIFAR10, T=10: 3.70 GB / 4.47 h vs 1.07 GB / 3.43 h
  - "SLTT maintains constant memory cost over the different number of time steps T, while the training memory of BPTT grows linearly in T. The memory occupied by SLTT for T time steps is always similar to that of BPTT for 1 time step."
  - Their DVS-Gesture time was nearly equal, which they attribute to the GPU's parallelism on small workloads.
  - Source: [SLTT, Meng et al., ICCV 2023, PDF](https://arxiv.org/pdf/2302.14311)
- **SLTT-K [measured]** (backprop at only K random timesteps). ImageNet NF-ResNet-34: 66.9 h (SLTT) vs 32.0 h (K=1) with about the same accuracy. NF-ResNet-101: 248 h vs 91.7 h at about 33.8 GB, while BPTT ResNet-101-scale needs about 90 GB at T=4. Abstract: more than 70% memory and more than 50% time reduction vs BPTT on ImageNet — [SLTT](https://arxiv.org/pdf/2302.14311)
- **OTTT vs SLTT [measured, same settings, 3 epochs]:**
  - CIFAR-10: OTTT 1.71 GB / 184.7 s per epoch vs SLTT 1.00 GB / 54.5 s
  - ImageNet: 19.38 GB / 7.52 h vs 8.47 GB / 2.23 h
  - DVS-Gesture: 3.38 GB / 236.6 s vs 2.08 GB / 67.2 s
  - So OTTT, which keeps presynaptic traces, used more memory and 3.4x more time than SLTT.
  - Source: [SLTT Table 3](https://arxiv.org/pdf/2302.14311)
- **S-TLLR [estimate, analytical, batch 1].**
  - Memory: BPTT is T x sum N(l), S-TLLR is 2 x sum N(l), so the ratio is T/2. That gives about 5x at T=10 and about 10x at T=20.
  - DVS-CIFAR10 VGG-9: 18.12 MB vs 3.62 MB. DVS-Gesture VGG-9: 16.13 vs 1.61 MB.
  - MACs: BPTT 2T x sum N(l)N(l-1) vs S-TLLR 3(T-Tl) x the same. That is about 1.3x fewer MACs for CIFAR10-DVS and about 2.7x for DVS-Gesture. For SHD, T=100, the RSNN uses *more* MACs.
  - Memory still grows with depth through sum N(l).
  - Source: [S-TLLR, Apolinario & Roy](https://arxiv.org/html/2306.15220)
- **TESS [author claims].** Memory is linear in neurons, about L·n instead of BPTT's T·L·n. It is within about 1.4% of BPTT on CIFAR10-DVS and matches it on DVS Gesture and CIFAR-100. It was shown on VGG-9-scale conv nets — [TESS, Apolinario, Roy, Frenkel, IJCNN 2025](https://arxiv.org/pdf/2502.01837). Traces Propagation notes that, among local rules, TESS had been shown on deeper conv architectures like VGG-9 — [arXiv 2509.13053](https://arxiv.org/pdf/2509.13053)

### Inferences
- **Memory [inference].** BPTT activation memory is about T x (sum of all layer activations) x batch. Conv layers have huge activation counts per parameter: early 32x32x64 maps dominate. So the conv regime is where online rules win memory most, and the gap scales with T x early-layer map size. This differs from our FC results, where we lose peak memory slightly. There, traces (per-synapse for e-prop-like rules, or per-presynaptic-neuron for OTTT-like rules) are comparable in size to BPTT's T x activations at small T.
- **Trace size [inference].** Our rule's trace size matters a lot for conv. Per-presynaptic-neuron traces (OTTT/SLTT style) cost about the size of one activation map, which is cheap. Per-synapse eligibility traces (e-prop style) in conv are weight-shared, so they must be stored per position or approximated. Naively that is Cout*Cin*k*k*H*W, which would blow memory. We should verify that our three-factor conv implementation factorizes the trace as presynaptic trace x postsynaptic surrogate, and accumulates into the weight gradient each step.
- **Kolen-Pollack [inference].** KP feedback still needs a spatial backward pass at each step, through B rather than W^T, unless it is genuinely layer-local. So time savings vs BPTT come mainly from not unrolling in time. Expect the SLTT-like 1.0-1.4x range, not big wins, unless T is large.
- **Whole-GPU mJ/step [inference].** Energy will track wall-clock x average power. Since dense GPUs don't exploit spike sparsity, our training-energy lead is mostly the time lead plus any lower DRAM traffic from smaller memory.

### Gaps
- No measured GPU numbers found this session for e-prop, OSTL or DECOLLE on conv SNNs at CIFAR scale. DECOLLE results are on small DVS conv nets, and e-prop/OSTL are mostly on RNN/FC. The S-TLLR appendix reportedly has "real GPU memory usage" but was not read.
- No paper found reporting *measured training energy (J)* on GPU for BPTT vs an online rule. Every source reports memory and time only.

## Q3. Typical per-layer firing rates in conv SNNs on CIFAR and the accuracy-vs-SOP trade-off of firing-rate regularization

### Takeaway
In direct-trained VGG-class SNNs on CIFAR-10 at T=6, per-layer firing rates fall from about 0.15-0.33 in layer 1 to about 0.03 in the last conv layer, with about 0.19 overall (OTTT). Notably, the online rule fired *more* in early layers and less in late layers than BPTT, with about equal total SOPs (1.98e8 vs 1.93e8). Activity regularization on CIFAR-10 buys only about 7-14% spike reduction before accuracy drops. On easy tasks like MNIST it buys 80-90%.

### Cited Findings
- **OTTT vs BPTT per-layer firing rates [measured].** VGG CIFAR-10, T=6 (Fig. 4), approximate values read from bars:
  - OTTT: L1 about 0.31-0.33, L2 about 0.20-0.22, L3 about 0.17, L4 about 0.15, L5 about 0.14, L6 about 0.10, L7 about 0.11, L8 about 0.03
  - BPTT: L1 about 0.16, L2 about 0.18, L3 about 0.14, L4-L5 about 0.19, L6 about 0.09, L7 about 0.12, L8 about 0.03
  - Overall about 0.19, or about 1.1 spikes per neuron over 6 steps. "Synaptic operations of models trained by OTTT and BPTT are about the same (1.98x10^8 vs 1.93x10^8)", because later layers have more channels and thus more synaptic ops per spike.
  - Source: [OTTT](https://arxiv.org/pdf/2210.04195)
- **Activity regularization [measured accuracy and spike counts].**
  - Baseline SVGG-11 (LIF, T=4) on CIFAR-10: 86.64%, spikerate 0.10.
  - Best regularized results: logits reg. 86.47% with -14.3% spikes, activations reg. 86.41% with -7.3%, KD 86.5% with -8.5%.
  - Accuracy starts dropping at about -8% (activation reg.) or about -20% (logits reg.) spike reduction on CIFAR-10. Over-regularization gives zero spikes, vanishing gradients and chance accuracy.
  - On MNIST SCNN, activation reg. gave -87.8% spikes at equal accuracy. On GSC, -26.7%.
  - No SOP or energy numbers are reported.
  - Source: [Reducing Activity with Distillation and Regularization, arXiv 2406.18350](https://arxiv.org/html/2406.18350v1)
- Narduzzi et al. (ICASSP 2022): L0/Lp activity regularization on ANNs reduces SynOps in converted SNNs, and Hoyer regularization had limited effect vs Lp. Tested on LeNet-5 and a 784-300-100-10 MLP — [arXiv 2204.01460](https://arxiv.org/abs/2204.01460v1)
- Breakeven spike rates from Q1 (about 5-7% at T of 5-10) are below the 10-19% typical rates above. By that analysis, typical CIFAR SNNs do not beat a quantized ANN twin **[estimate]** — [arXiv 2409.08290](https://arxiv.org/html/2409.08290v3)

### Inferences
- **Layer 1 dominates our spike penalty's leverage [inference].** OTTT shows that online rules may raise early-layer rates. Early layers have large maps but small Cout, while late layers have large Cout*k*k fan-out. A uniform mu on spikes therefore weights layers unequally in SOP terms. A fan-out-weighted penalty (mu_l proportional to Cout_{l+1}*k^2) would target SOPs directly.
- **Expect smaller gains on CIFAR [inference].** On CIFAR, expect a much smaller SOP reduction at iso-accuracy from mu than on MNIST/FC: tens of percent, not 80-90%. "Energy to reach a target accuracy" should be reported at several target accuracies.

### Gaps
- No CIFAR-100 per-layer rate tables found. The 2406.18350 per-layer rates exist only as a figure.
- No source found that sweeps a spike penalty under a *local* rule vs BPTT on conv nets.

## Q4. Non-spiking CNNs: MACs on nonzero activations, L1-induced activation sparsity, and measured energy on dense GPUs

### Takeaway
"Effective MACs" for CNNs = MACs whose input activation is nonzero. Natural ReLU sparsity is often around 40-70%, and Hoyer/L1 regularization can push it much higher at little accuracy cost. Measured speedups exist only with specialized sparse-input kernels on CPUs (Kurtz et al. 2020) or sparse accelerators. I found no evidence of measured energy reduction from activation sparsity on stock dense GPUs (cuDNN).

### Cited Findings
- Kurtz et al., ICML 2020. Hoyer-metric regularizer plus FATReLU (forced activation threshold) makes activation maps much sparser "without accuracy loss" on popular ImageNet models. Combined with a sparse-input convolution algorithm, this gives end-to-end speedups on Intel CPUs **[measured on CPU]** — [PMLR v119](https://proceedings.mlr.press/v119/kurtz20a.html); [PDF](https://research-explorer.ista.ac.at/download/9415/9421/2020_PMLR_Kurtz.pdf)
- In the twin-QNN framing, activation sparsity gamma directly reduces ANN MACs by (1-gamma). Ignoring it makes SNN comparisons unfair — [arXiv 2409.08290](https://arxiv.org/html/2409.08290v3); [arXiv 2311.10802](https://arxiv.org/pdf/2311.10802)
- Hoefler et al. survey of sparsity in DL covers activation sparsity and hardware support (not deeply read this session) — [arXiv 2102.00554](https://arxiv.org/pdf/2102.00554)

### Inferences
- **Dense GPUs ignore sparsity [inference].** On dense GPUs, neither ReLU zeros nor binary spikes reduce FLOPs executed, so measured inference mJ/image will reflect dense compute. Our SOP and effective-MAC numbers are hardware-agnostic estimates and must be labelled so.
- **Fair CNN baseline [inference].** Report the CNN's effective MACs (nonzero inputs) with and without an L1 activation penalty, matched to our mu. Otherwise the SNN-vs-CNN SOP comparison credits the SNN with sparsity the CNN could also get.

### Gaps
- Kurtz exact speedup and sparsity numbers not extracted (PDF not read).
- No measured GPU energy study of activation sparsity found.

## Q5. Architecture choices that widen or shrink the efficiency gap between a local rule and BPTT

### Takeaway
The training-memory gap grows linearly with T and with total activation size: deep, wide, high-resolution early layers. Larger T, deeper nets and bigger maps all favor the local rule (SLTT: 3x at T=6, about 5x at T=20; OTTT: about 10x at T=30). Online rules must drop temporal BN (use weight standardization or NF-ResNets), which can cost a bit of accuracy. The time gap stays modest on GPU. Inference energy favors small T, low rates, max-pooling and IF neurons, regardless of training rule.

### Cited Findings
- BPTT memory is Omega(T) and SLTT/OTTT memory is constant in T. The measured slope is about 1.2 GB per timestep at batch 128 for VGG CIFAR-10 — [OTTT Fig. 2](https://arxiv.org/pdf/2210.04195); [SLTT](https://arxiv.org/pdf/2302.14311)
- Depth/width: ImageNet NF-ResNet-34 saved 20 GB (28.4 vs 8.5 GB). ResNet-101-scale BPTT needs about 90 GB at T=4, while SLTT-2 needs 34 GB **[measured]** — [SLTT](https://arxiv.org/pdf/2302.14311)
- Analytical memory ratio T/2, with depth entering both sides through sum N(l) **[estimate]** — [S-TLLR](https://arxiv.org/html/2306.15220)
- BN: temporal BN is incompatible with T-independent memory, so OTTT uses sWS/NF-ResNet and SLTT uses NF-ResNets/WS — [OTTT](https://arxiv.org/pdf/2210.04195); [SLTT](https://arxiv.org/pdf/2302.14311)
- Accuracy vs T: SLTT matches or exceeds BPTT for T < 30 on DVS data and stays comparable at T=50. The approximation degrades with large tau (slow leak) — [SLTT §5.5](https://arxiv.org/pdf/2302.14311)
- Inference energy: small T and low spike rate are required (T<4, rate <7%), and IF is cheaper than LIF **[estimate]** — [arXiv 2409.08290](https://arxiv.org/html/2409.08290v3); [Dampfhoffer, HAL](https://hal-cea.archives-ouvertes.fr/cea-03852141v1)
- Training with batch size 1 under OTTT on VGG CIFAR-10: 88.07% vs 88.20% at batch 128 (20 epochs). This shows online rules work in the regime where BPTT's batch-parallel advantage disappears — [OTTT Table 4](https://arxiv.org/pdf/2210.04195)

### Inferences
- **What widens our training lead [inference]:**
  - larger T
  - large early feature maps (no early stride, CIFAR at full resolution, DVS inputs)
  - deeper nets with skip connections (NF-ResNet style)
  - BN-free designs, since BN forces a time-unrolled pass
  - stateful neurons with short time constants, so the local approximation is accurate
  - small batch sizes and on-device settings
- **What shrinks it [inference]:**
  - T in the 1-4 range, which BPTT handles cheaply and which inference energy favors anyway
  - aggressive early downsampling
  - tdBN/temporal BN, which BPTT can use to gain accuracy
  - large-tau leaks
  - architectures whose memory is dominated by parameters/optimizer state rather than activations, such as wide FC heads. That matches our FC result of losing peak memory slightly.
- **Encoding [inference].** Direct encoding moves first-layer cost to MACs, which is bad for inference SOP-energy, but enables small T, which is good for both. Rate encoding needs larger T, which widens the training-memory lead but raises inference SOPs. Report both settings.
- **Pooling [inference].** Max-pool keeps spikes binary, so downstream layers stay AC-only. Average pool creates non-binary inputs that a strict counter should charge as MACs.
- **SOP-weighted penalty [inference].** Because SOPs are dominated by high-Cout late layers, a fan-out-weighted mu should maximize SOP reduction per unit accuracy. OTTT's finding that local rules shift spikes to early layers suggests checking per-layer rates for our rule vs BPTT.

### Gaps
- No direct study found comparing local-vs-BPTT efficiency gaps across a controlled architecture sweep (depth x width x T x pooling). Most claims above are inferred from scaling laws and the OTTT/SLTT measurements.
- No source measured whole-GPU training energy (J) for online vs BPTT conv SNNs.
