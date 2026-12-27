# Spiking convolutional networks trained without backprop through the network: architectures and conv credit assignment

Scope note: This file goes deeper than the prior team report (`reports/SNN CIFAR accuracy without backprop.md`). It focuses on exact architectures, how error reaches conv layers, and how pooling and normalization are handled. "Reported" means the number appears in the linked primary source. Anything under "Inferences" is my reasoning. The tool budget was about 15 calls, so several methods in the brief (e-prop conv, OSTTP, BRP-SNN, spiking sign-symmetry) are listed under Gaps rather than covered.

## Q1. Exact architecture, T, encoding, epochs, accuracy and same-net BPTT for each method

### Takeaway
Only two spiking papers give a same-architecture comparison between a spatially local rule and a BP-style baseline on static CIFAR: **TESS** (VGG-9, T=6) and **OPZO** (a 5-layer conv net, T=6, with DFA, OPZO and local-readout arms on identical nets). OPZO is the only one that states its conv architecture in full, and the only one that has fixed-random DFA, learned direct feedback, local readouts and spatial BP all on the same network. DECOLLE, S-TLLR and Frenkel's DRTP give useful architecture and implementation details, but each has a caveat. DECOLLE has no BPTT run and is neuromorphic only. S-TLLR's main variant still backpropagates spatially. DRTP is non-spiking (tanh).

### Cited Findings

**TESS (Apolinario & Roy, 2025)**: [arXiv 2502.01837](https://arxiv.org/html/2502.01837)
- Network: "VGG-9" for every experiment, and the BPTT and S-TLLR baselines use the same VGG-9. The paper gives **no layer table**: channels, kernels, pooling type and normalization are not stated in the HTML version — [TESS](https://arxiv.org/html/2502.01837)
- T=6 for CIFAR-10/100, 10 for CIFAR10-DVS (48×48 frames) and 20 for DVS Gesture (75 ms frames resized to 32×32). Static images are "presented to the SNN for 6 time steps", which reads as direct (repeated analog) input but is not stated explicitly — [TESS](https://arxiv.org/html/2502.01837)
- Training: 200 epochs, Adam at lr 1e-3, lr halved after 5 epochs without validation improvement. Batch 128 for CIFAR, 64 for CIFAR10-DVS, 16 for Gesture. Augmentation on CIFAR: pad 4, random crop, cutout, horizontal flip, normalization — [TESS](https://arxiv.org/html/2502.01837)
- Neuron: leak γ=0.5, threshold 0.6, surrogate Ψ(u)=0.3·max(1−|u−v_th|,0). Traces: λ_pre=0.5, λ_post=0.2, α_pre=1. Weights update every step (t_l=0) — [TESS](https://arxiv.org/html/2502.01837)
- Accuracy, TESS vs BPTT vs S-TLLR on the same VGG-9: CIFAR-10 92.55±0.16 / 92.55±0.06 / 91.88±0.28. CIFAR-100 70.00±0.34 / 69.28±0.37 / 68.00±0.71. CIFAR10-DVS 75.00±0.65 / 76.40±0.66 / 75.14±1.37. DVS Gesture 98.56±0.31 / 97.95±0.68 / 98.48±0.37 — [TESS](https://arxiv.org/html/2502.01837)
- Not evaluated: MNIST, F-MNIST and Tiny ImageNet — [TESS](https://arxiv.org/html/2502.01837)
- Only one ablation is reported, on the non-causal trace term α_post ∈ {−1, 0, +1}. CIFAR-10 goes 89.93 / 91.99 / 92.55 and CIFAR-100 goes 62.49 / 68.19 / 70.00, so the post-synaptic (non-causal) trace term is worth about 2.6 points on CIFAR-10 and 7.5 on CIFAR-100 — [TESS](https://arxiv.org/html/2502.01837)
- Cost at batch 1 on CIFAR-10: BPTT 3623.90M MACs and 6.83 MB, against TESS 5.48M MACs and 2.27 MB — [TESS](https://arxiv.org/html/2502.01837)
- No code link appears in the paper — [TESS](https://arxiv.org/html/2502.01837)

**S-TLLR (Apolinario & Roy, TMLR 2025)**: [arXiv 2306.15220](https://ar5iv.labs.arxiv.org/html/2306.15220), code [github.com/mapolinario94/S-TLLR](https://ar5iv.labs.arxiv.org/html/2306.15220) (repo link as stated in the paper)
- VGG-9 is **64C3-128C3-AP2S2-256C3-256C3-AP2S2-512C3-512C3-AP2S2-512C3-512C3-AP2S2-FC**, with leak 0.5 and threshold 0.8. The paper says "instead of batch normalization, we use weight standardization" — [S-TLLR](https://ar5iv.labs.arxiv.org/html/2306.15220)
- Training: 300 epochs for vision, Adam at lr 1e-3. DVS-CIFAR10 uses T=10 at 48×48, DVS Gesture T=20, N-Caltech101 T=10 — [S-TLLR](https://ar5iv.labs.arxiv.org/html/2306.15220)
- Results, BPTT vs S-TLLR on the same VGG-9: DVS-CIFAR10 75.44 vs 75.6 (T_l=0). DVS Gesture 95.58 vs 97.72. N-Caltech101 65.92 vs 66.06 — [S-TLLR](https://ar5iv.labs.arxiv.org/html/2306.15220)
- **Spatial credit in the main variant is still layer-to-layer BP at each time step**: δ(l) = a(l+1) ⊙ (W(l+1)ᵀ δ(l+1)). A DFA variant exists but is reported only on SHD with a recurrent SNN: 74.60 with DFA, 78.24 with the BP signal, 70.57 with BPTT — [S-TLLR](https://ar5iv.labs.arxiv.org/html/2306.15220)

**OPZO (online pseudo-zeroth-order) and its DFA baseline**: [arXiv 2407.12516](https://arxiv.org/html/2407.12516)
- 5-layer conv net for CIFAR-10/100 and DVS: **128C3-AP2-256C3-AP2-512C3-AP2-512C3-FC**. Deeper 9-layer net: 64C3-128C3-AP2-256C3-256C3-AP2-512C3-512C3-AP2-512C3-512C3-FC. MNIST and N-MNIST use FC 800-800 — [OPZO](https://arxiv.org/html/2407.12516)
- Normalization: **scaled weight standardization** on conv nets, with no BN mentioned. Neuron V_th=1 and λ=0.5. Sigmoid-like surrogate with a₁=0.25 — [OPZO](https://arxiv.org/html/2407.12516)
- Encoding: static images enter as real-valued current at every step (direct coding). T=6 for static data, 10 for DVS-CIFAR10, 20 for Gesture, 30 for N-MNIST — [OPZO](https://arxiv.org/html/2407.12516)
- Training: 300 epochs for CIFAR and DVS, 50 for MNIST. AdamW at lr 2e-4 with wd 2e-4, cosine to 0, batch 128. Built on the OTTT online framework — [OPZO](https://arxiv.org/html/2407.12516)
- Table 1, CIFAR-10 / CIFAR-100. Spatial BP & SG 89.99 / 64.82. DFA 79.90 / 49.50. DFA with local readouts 82.38 / 54.76. OPZO 85.74 / 60.93. OPZO with local readouts 89.42 / 64.77. Pure zeroth-order (ZO_sp) 49.04 / 22.26 — [OPZO](https://arxiv.org/html/2407.12516)
- MNIST with FC 800-800: BP 98.38, DFA 98.05, OPZO 98.34. DVS-CIFAR10: BP 75.43, DFA 60.60, OPZO 72.77, OPZO+LL 77.47 — [OPZO](https://arxiv.org/html/2407.12516)
- The baseline is "spatial BP & SG" inside the online OTTT framework, **not full BPTT** — [OPZO](https://arxiv.org/html/2407.12516)
- 9-layer net on CIFAR-100: spatial BP 65.96. DFA+LL 52.94. OPZO+LL 65.87. OPZO+LL+IGL 66.13 — [OPZO](https://arxiv.org/html/2407.12516)
- No code link appears in the paper text — [OPZO](https://arxiv.org/html/2407.12516)

**DECOLLE (Kaiser, Mostafa & Neftci, Front. Neurosci. 2020)**: [Frontiers](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00424/full)
- DvsGesture network, input 2×32×32: 64 channels with 7×7 conv and 2×2 max-pool; 128 channels with 7×7 conv; 128 channels with 7×7 conv and 2×2 max-pool. Dropout 0.5 after each block. The output sizes imply no padding. The same 3-layer conv net is used for N-MNIST — [DECOLLE](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00424/full)
- Spiking is applied after pooling. Normalization is not stated — [DECOLLE](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00424/full)
- 1 ms steps. AdaMax optimizer. Smooth-L1/MSE local loss. Regularizers keep membrane below threshold and enforce a minimum firing rate — [DECOLLE](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00424/full)
- Results: N-MNIST 0.96±0.12% error, DvsGesture 4.46±0.16% error. **No same-net BPTT run**: "it is not practical to train the DECOLLE convolutional network using BPTT" — [DECOLLE](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00424/full)
- No static CIFAR in the original paper. The 62.05 / 33.89 ResNet figure in the prior report is a third-party reimplementation.

**DRTP / DFA / FA on conv nets (Frenkel, Lefebvre & Bol, 2019): non-spiking (tanh)**: [arXiv 1909.01311](https://arxiv.org/abs/1909.01311)
- CIFAR-10 CONV net: two conv layers with 64 and 256 3×3 kernels (stride 1, pad 1), each followed by 2×2 max-pool, then FC 1000-1000-10 with sigmoid outputs. MNIST CONV: one conv layer of 32 5×5 kernels, max-pool, FC 1000, then 10 outputs — [DRTP Tables 1–2](https://arxiv.org/abs/1909.01311)
- CIFAR-10 test error, trained conv layers with augmentation: BP 25.27, FA 28.16, DFA 29.49, DRTP 34.39. With **random fixed** conv layers: BP 27.87, FA 28.52, DFA 28.46, DRTP 31.04 — [DRTP Table 2](https://arxiv.org/abs/1909.01311)
- MNIST error, trained conv with no dropout: BP 0.93, FA 1.22, DFA 1.31, DRTP 1.48. With random conv layers: 1.21 / 1.30 / 1.25 / 1.82 — [DRTP Table 1](https://arxiv.org/abs/1909.01311)
- The authors' reading: "For CONV networks, if kernels are trained, only BP is able to provide a significant advantage... FA only provides a slight improvement, while DFA and DRTP are negatively impacted." They blame a "bottleneck effect", with the angle between BP and DFA/DRTP updates in conv layers near 90° (Suppl. Fig. S3) — [DRTP](https://arxiv.org/abs/1909.01311)

**LLS (Apolinario, Roy & Roy, WACV 2025): non-spiking, but it is the per-layer fixed-basis mechanism TESS reuses**: [arXiv 2405.15868](https://arxiv.org/html/2405.15868v2)
- Architectures: SmallConv is Conv32-MaxPool-Conv64-MaxPool-Conv128-AdaptiveAvgPool(2,2)-Linear512. SmallConvL has 96/192/512 channels and Linear1024. VGG8 has 128-256-MP-256-256-MP-512-512-AAP(2,2)-Linear1024 (the table is hard to parse). All use 3×3 kernels, and **every block has BN** followed by LeakyReLU — [LLS](https://arxiv.org/html/2405.15868v2)
- SmallConv with LLS: MNIST 99.50, F-MNIST 90.54, CIFAR-10 77.79 — [LLS](https://arxiv.org/html/2405.15868v2)
- SmallConvL, BP / DFA / LLS: MNIST 99.62 / 97.90 / 99.57. CIFAR-10 87.57 / 71.53 / 84.10. CIFAR-100 62.25 / 44.93 / 55.32 — [LLS](https://arxiv.org/html/2405.15868v2)
- VGG8, BP / local losses / LLS / LLS-MxM: CIFAR-10 94.12 / 91.93 / 88.64 / 90.89. CIFAR-100 73.69 / 69.26 / 58.84 / 68.81. **Tiny ImageNet 61.10 / 54.00 / 35.99 / 51.41** — [LLS](https://arxiv.org/html/2405.15868v2)
- The paper has no spiking results — [LLS](https://arxiv.org/html/2405.15868v2)

**ETLP (Quintana et al., Neuromorph. Comput. Eng. 2024)**: [arXiv 2301.08281](https://arxiv.org/pdf/2301.08281)
- Three factors: a presynaptic trace, the postsynaptic voltage, and projected labels as the third factor. Tested on event-based vision and audio with feedforward and recurrent SNNs, against BPTT, e-prop and DECOLLE. The authors say it needs threshold adaptation and recurrence for rich temporal structure — [ETLP](https://arxiv.org/pdf/2301.08281) (from the search abstract; the full text was not fetched)

### Inferences
- TESS's VGG-9 is very probably the S-TLLR VGG-9 above, since the authors and the name are the same: 64-128-AP-256-256-AP-512-512-AP-512-512-AP-FC, with weight standardization instead of BN. TESS uses threshold 0.6 where S-TLLR uses 0.8. This is not confirmed in the TESS text, so check the PDF or contact the authors.
- TESS on CIFAR is LLS (square-wave basis, per layer) made spiking with S-TLLR's traces. LLS on non-spiking VGG8 reaches 88.64 / 58.84, while TESS on VGG-9 reports 92.55 / 70.00. That is a jump of about 11 points on CIFAR-100 from the same error mechanism. The difference in network, training recipe and spiking temporal credit could explain part of it, but it should be treated as unexplained until replicated.
- OPZO's comparison is the cleanest available, but its baseline is online spatial BP (OTTT-style) rather than BPTT. OTTT is known to sit close to BPTT, but the gap on this particular net is not reported.

### Gaps
- TESS layer table and normalization: not in the HTML version.
- No spiking local-rule paper found on **Tiny ImageNet**. LLS reports it for non-spiking nets only. Local Tandem Learning ([arXiv 2210.04532](https://arxiv.org/abs/2210.04532)) reports Tiny ImageNet, but it uses a layer-wise ANN teacher, so it is not admissible here.
- No spiking local-rule paper found on **F-MNIST** with conv layers.
- e-prop conv variants, OSTTP (Frenkel's online spatio-temporal target projection), BRP-SNN, and spiking sign-symmetry were not reached within the tool budget.
- ETLP's conv architecture and numbers were not fetched.

## Q2. How error reaches conv layers, which delivery worked best, and whether any SNN paper tests KP or learned feedback on conv layers

### Takeaway
Three delivery schemes appear in the literature. (a) A direct fixed random projection of the output error to every layer (DFA, DRTP). (b) A direct but learned projection (OPZO's zeroth-order Jacobian estimate). (c) Per-layer local error, either a fixed random readout (DECOLLE), a fixed class-specific basis (TESS/LLS), or a trainable FC readout (OPZO/DFA "w/ LL"). On the same conv nets, per-layer local error beats learned direct feedback, which beats fixed DFA. **No spiking paper was found that tests Kolen-Pollack or sign-symmetry on conv layers.**

### Cited Findings
- **TESS delivery**: each layer l has a fixed binary B(l) of size C×n(l), where n(l) is the layer's neuron count. Its columns are square waves at distinct frequencies per class. The learning signal is m(l)[t] = B(l)ᵀ(softmax(B(l)·o(l)[t]) − y*), computed from the layer's own output spikes at each step. The paper does not say whether conv maps are pooled before projection — [TESS](https://arxiv.org/html/2502.01837)
- **LLS (the source of TESS's mechanism) pools first**: "we reduce the dimensions of h(l)… by using average pooling before projecting it", using AdaptiveAvgPool to at most 2048 features. Each layer is updated independently: "all layers can be updated independently of the rest of the model" — [LLS](https://arxiv.org/html/2405.15868v2)
- **DECOLLE delivery**: a fixed random matrix G_l per layer, "initialized uniformly", maps the layer's activations to a local classifier output (11 outputs on DvsGesture) placed after dropout. The error comes back through sign-concordant feedback weights H_l with multiplicative Gaussian noise. Gradients are "set to zero" for non-local terms, so nothing flows between layers or across time steps — [DECOLLE](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00424/full)
- **OPZO delivery**: noise α·z is injected into each layer in the forward pass. Each layer keeps a feedback matrix M ← λM + (1−λ)·z·õᵀ/α, which is a learned estimate of the Jacobian, with momentum λ=0.99999. The update is M·∇_o L, so the error is **broadcast directly** to each layer rather than chained. The paper does not say how M is shaped for conv feature maps — [OPZO](https://arxiv.org/html/2407.12516)
- **OPZO / DFA "w/ LL"**: "a fully connected readout for each layer with supervised loss" (r^l = R^l s^l), with the local loss scaled by 0.01. It is not stated whether pooling comes before the readout — [OPZO](https://arxiv.org/html/2407.12516)
- **Ranking on identical spiking conv nets (OPZO 5-layer, CIFAR-10 / CIFAR-100)**: fixed DFA 79.90 / 49.50, then DFA+LL 82.38 / 54.76, then learned-direct OPZO 85.74 / 60.93, then OPZO+LL 89.42 / 64.77, against spatial BP at 89.99 / 64.82 — [OPZO](https://arxiv.org/html/2407.12516)
- **Ranking on non-spiking SmallConvL, CIFAR-10 / CIFAR-100**: DFA 71.53 / 44.93, LLS (per-layer fixed basis) 84.10 / 55.32, BP 87.57 / 62.25 — [LLS](https://arxiv.org/html/2405.15868v2)
- **Fixed DFA/DRTP barely trains conv kernels**: random fixed conv layers matched or beat DFA- and DRTP-trained ones on CIFAR-10 (DFA 71.54 vs 70.51; DRTP 68.96 vs 65.61, with augmentation). The authors attribute this to the bottleneck effect, with update angles near 90° — [DRTP](https://arxiv.org/abs/1909.01311)
- **Learned feedback in spiking nets**: Spike-based Alignment Learning (SAL) learns feedback weights with a spike-timing Hebbian/anti-Hebbian rule and claims "competitive performance in deep networks". The abstract gives no numbers — [SAL arXiv 2503.02642](https://arxiv.org/abs/2503.02642). A search snippet says its conv layers use FA rather than learned feedback because of weight sharing, and that KP is a baseline. The full text was not verified — [search result for arXiv 2503.02642](https://arxiv.org/pdf/2503.02642)
- A 2019 RDD paper learned feedback weights using LIF spiking neurons, but then used them in a **non-spiking** conv net on CIFAR-10 — [arXiv 1910.01689](https://arxiv.org/pdf/1910.01689)
- Non-spiking KP on a weight-shared ResNet-18 on ImageNet: top-1 error 29.2 against BP 30.1 and FA 97.4 — [Akrout et al.](https://arxiv.org/abs/1904.05391)

### Inferences
- The method closest to our rule is **OPZO**: a direct, learned (not fixed) feedback matrix per layer, used inside a three-factor online update. Its gap to spatial BP is 4.25 / 3.89 points on this net, compared with DFA's 10.09 / 15.32. That suggests our direct KP path should land between DFA and BP on conv layers. KP learns from the forward weights rather than from noise, but both learn feedback, so OPZO is the closest published analogue. This is an inference, not a measurement.
- Layerwise KP through `conv_transpose` with learned feedback kernels would be new for SNNs, going by everything found here. The nearest evidence is Akrout's non-spiking ResNet. A per-layer local readout arm (fixed B or square-wave basis, applied to average-pooled maps) is the **evidence-backed** fallback and fits our three-factor form: m_i = Bᵀ(f(B·pool(o)) − y), upsampled back over the pooling window.
- Practical detail: for a conv layer with C_out×H×W outputs, every published local-error method we read reduces spatial size before projecting. LLS uses AdaptiveAvgPool, and DECOLLE uses a dense readout after max-pool. A full C×(C_out·H·W) projection is not used. With average pooling, the transpose spreads m evenly across each pooled window (m/|window|), so every unit in a map region receives the same class signal. That is hand-computable and allowed by our guard.

### Gaps
- None of the papers states how DFA or OPZO feedback is shaped for conv feature maps: whether it is per unit, per channel broadcast, or pooled.
- No spiking conv paper tests KP or sign-symmetry with conv_transpose feedback. SAL's conv handling is unverified.
- No paper compares a layerwise transposed-conv learned feedback path against per-layer local readouts on spiking conv nets.

## Q3. Pooling and normalization under local rules

### Takeaway
The spiking local-rule papers that state their setup avoid BatchNorm. S-TLLR and OPZO use (scaled) weight standardization, and DECOLLE uses dropout plus firing-rate and membrane regularizers. Average pooling is the most common choice (S-TLLR, OPZO, and LLS's projection). DECOLLE and DRTP use max-pool. Non-spiking LLS uses BN in every block.

### Cited Findings
- S-TLLR VGG-9 uses AP2S2 average pooling, and "instead of batch normalization, we use weight standardization" — [S-TLLR](https://ar5iv.labs.arxiv.org/html/2306.15220)
- OPZO uses AP2 pooling and scaled weight standardization on conv nets, with no BN mentioned — [OPZO](https://arxiv.org/html/2407.12516)
- DECOLLE uses 2×2 max-pool with spiking after the pool, dropout 0.5, and regularizers that keep the membrane below threshold and enforce a minimum firing rate. No normalization is stated — [DECOLLE](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00424/full)
- TESS does not mention BN or pooling — [TESS](https://arxiv.org/html/2502.01837)
- LLS (non-spiking) uses BN in every Conv, DW and Linear block, MaxPool between stages, and AdaptiveAvgPool before projection — [LLS](https://arxiv.org/html/2405.15868v2)
- Frenkel's DRTP conv nets use 2×2 max-pool with stride 2, and no BN is mentioned — [DRTP](https://arxiv.org/abs/1909.01311)

### Inferences
- Weight standardization fits our guard better than BN. It is a per-filter function of W alone, and its training-mode statistics do not depend on the batch. However, it needs a hand-derived Jacobian through the standardization when updating raw W. Alternatives: apply the update to the standardized weights and re-standardize, or (simplest) keep no normalization and use a per-layer threshold or gain init. "BN at inference only" was not found in any source.
- Average pooling is linear, so the feedback is simply the upsampled m divided by the window size. Max pooling needs the forward argmax mask. That is a local forward quantity, so it is admissible, but with spikes the argmax has many ties. Pooling spike counts (DECOLLE puts spiking after the pool) or average pooling avoids this. Recommendation: use AP2 as in S-TLLR and OPZO.

### Gaps
- No ablation of BN vs WS vs none under a local spiking rule was found.

## Q4. Do shallow SCNNs (2–4 conv layers) trained locally get close to BPTT?

### Takeaway
There is no spiking evidence for 2–3 conv layers on static CIFAR with a same-net BP baseline. The closest are OPZO's 4-conv spiking net (OPZO+LL within 0.6 / 0.05 points of spatial BP; DFA 10 / 15 points behind) and non-spiking 2–3 conv nets (LLS SmallConvL is 3.5 / 6.9 points behind BP; DRTP and DFA on 2 conv layers are 4–9 points behind BP). DECOLLE's 3-conv net reaches 95.5% on DvsGesture, but it has no BPTT run on the same net.

### Cited Findings
- OPZO's 4-conv + FC spiking net on CIFAR-10 / CIFAR-100: OPZO+LL 89.42 / 64.77 vs spatial BP 89.99 / 64.82. OPZO alone 85.74 / 60.93. DFA 79.90 / 49.50 — [OPZO](https://arxiv.org/html/2407.12516)
- Frenkel's non-spiking 2-conv (64, 256) + FC 1000-1000 on CIFAR-10 with augmentation: BP 74.73, FA 71.84, DFA 70.51, DRTP 65.61. MNIST with 1 conv layer: BP 99.07, DFA 98.69, DRTP 98.52 — [DRTP](https://arxiv.org/abs/1909.01311) (accuracy = 100 − reported error)
- Non-spiking 3-conv SmallConvL on CIFAR-10 / CIFAR-100: LLS 84.10 / 55.32 vs BP 87.57 / 62.25. SmallConv LLS reaches 99.50 on MNIST and 90.54 on F-MNIST — [LLS](https://arxiv.org/html/2405.15868v2)
- DECOLLE's 3-conv spiking net: DvsGesture 95.54% (4.46% error), N-MNIST 99.04%. No same-net BPTT — [DECOLLE](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00424/full)
- On MNIST, spiking FC 800-800 trained with DFA or OPZO is within 0.33 and 0.04 points of BP (98.05 / 98.34 vs 98.38). MNIST does not separate the rules — [OPZO](https://arxiv.org/html/2407.12516)

### Inferences
- On MNIST and F-MNIST, any of these rules should land within about 0.5–1 point of BP with 2–3 conv layers, so those benchmarks will not tell the rules apart. CIFAR-10 and CIFAR-100 are where the gap is measurable, roughly 3–15 points depending on how error is delivered. This is extrapolated from non-spiking LLS and DRTP and from the 4-conv OPZO net.

### Gaps
- No spiking 2–3 conv local-rule result on static CIFAR with a same-net BPTT baseline.
- No spiking local-rule result on Tiny ImageNet.

## Q5. Which architecture to choose for a fair BPTT-vs-local comparison, and why

### Takeaway (inference)
Use the **OPZO 5-layer net (128C3-AP2-256C3-AP2-512C3-AP2-512C3-FC, scaled weight standardization, no BN, direct input, T=6)** as the main CIFAR architecture. It is the only spiking conv net with published numbers for spatial BP, fixed DFA, learned direct feedback, and per-layer local readouts on identical layers. That gives us four external anchors for our KP-direct, KP-layerwise and local-readout arms. Run a 2-conv pilot first (64-AP2-256-AP2 with 3×3 kernels, then an FC head, as in Frenkel's net), because it has published non-spiking BP, FA, DFA and DRTP numbers and is cheap enough for T=25 trace memory.

### Cited Findings
- OPZO's architecture, normalization, encoding and full table of arms on identical nets — [OPZO](https://arxiv.org/html/2407.12516)
- The TESS/S-TLLR VGG-9 has same-net BPTT anchors (92.55 / 69.28), but TESS gives no layer table, and S-TLLR's VGG-9 has 8 conv layers — [TESS](https://arxiv.org/html/2502.01837), [S-TLLR](https://ar5iv.labs.arxiv.org/html/2306.15220)
- Frenkel's 2-conv net has non-spiking BP, FA, DFA, DRTP and random-conv controls — [DRTP](https://arxiv.org/abs/1909.01311)

### Inferences
- Reasons for choosing the OPZO net:
  1. It uses direct feedback and local readouts on the same layers, which maps onto our `direct` and `layerwise` KP paths plus a local-readout control.
  2. It uses average pooling and no BN, so every backward-like quantity (average-pool upsampling, conv_transpose feedback) can be computed by hand under the guard.
  3. It has 4 conv layers, deep enough that conv credit assignment matters, without the compounding problems of VGG-9 (8 conv layers).
- Fairness controls for our own runs:
  1. The BPTT arm uses the exact same net, T, encoding, epochs and optimizer.
  2. Add a frozen random-conv control. Frenkel shows DFA-trained kernels can fail to beat random ones.
  3. Report MNIST and F-MNIST but do not use them to judge. Use CIFAR-10 and CIFAR-100 for that.
  4. Hold T fixed across arms. Note that all published anchors use T=6 with direct coding, not Bernoulli input at T=25.
- Cost warning: at 32×32, the OPZO net's first layer has 128×32×32 = 131k neurons, each needing eligibility traces. Our eps is presynaptic (per input unit, unfolded), so trace memory scales with input maps rather than with synapses. Still, a T=25 BPTT baseline on this net will be memory-heavy. Consider halving the channels (64-128-256-256) for both arms, and say so explicitly. The published anchors would then become approximate.
- Tiny ImageNet: there is no admissible spiking anchor, and non-spiking LLS falls far behind BP (35.99 vs 61.10 for the fixed basis; 51.41 for the learned-combination variant). Expect large gaps there. Treat it as stretch scope.

### Gaps
- No published spiking result uses our exact combination (KP feedback, Bernoulli input, T=25, conv layers).
- TESS's exact layer configuration is unconfirmed, which limits using it as a replication target.
