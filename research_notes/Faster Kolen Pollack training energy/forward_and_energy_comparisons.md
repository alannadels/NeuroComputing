# Cutting CNN forward-pass cost, and published training time/energy comparisons of feedback-alignment-family rules vs backprop

Context: VGG8B (conv-BN-ReLU) on CIFAR-10/100. Forward pass is 8.1 ms of a 24.3 ms training step for our Kolen-Pollack (KP) rule; backprop (BP) is 7.6 of 24.2 ms. ReLU outputs are about 40-50% nonzero. Target: ordinary GPUs, no special sparse hardware.

## Q1. Activation sparsity during training (Hoyer regularization, FATReLU, top-k, k-WTA): does it cut GPU wall-clock, or only multiply-accumulates (MACs)?

### Takeaway
Every published speedup from activation sparsity that I found was measured on CPUs (inference only) or on simulated or custom accelerators. I found no measured wall-clock speedup for CNN training on an ordinary GPU from ReLU activation sparsity at the 50-60% zero levels we see. On dense GPU convolution kernels, this kind of sparsity lowers the MAC count but not the run time.

### Cited Findings
- Kurtz et al. (ICML 2020) combine a Hoyer-metric regularizer with FATReLU (a per-layer threshold that zeroes small positive activations). They report that most image-classification architectures tolerate much sparser activations with no accuracy loss. Their speedups come from a CPU sparse-input convolution algorithm and are for inference only, not training. — [PMLR](https://proceedings.mlr.press/v119/kurtz20a.html); [ISTA PDF](https://research-explorer.ista.ac.at/download/9415/9421/2020_PMLR_Kurtz.pdf)
- Sarma et al. exploit ReLU sparsity in both the forward and backward passes of CNN training. They report 1.68x-3.30x speedup over a sparsity-agnostic baseline, but on a hardware-accelerator design, not a GPU. They also note that the sparsity of the output gradient is known in advance from the ReLU mask. — [arXiv 2109.07710](https://arxiv.org/pdf/2109.07710)
- SWAT (Raihan & Aamodt, NeurIPS 2020) sparsifies weights and activations and cuts training FLOPs by 80% on ResNet-50/ImageNet. The 3.3x training speedup is on a *simulated* sparse accelerator. — [arXiv 2001.01969](https://arxiv.org/abs/2001.01969v3)
- Procrustes notes that batch norm placed between conv and ReLU destroys the gradient sparsity that ReLU would otherwise create in the backward pass. Our conv-BN-ReLU VGG8B has exactly this layout. — [arXiv 2009.10976](https://arxiv.org/pdf/2009.10976)
- An earlier GPU-focused paper (2018) says GPU-friendly use of dynamic sparsity is hard. Removing rows or columns to form smaller matrices costs enough on GPUs to cancel the speedup unless sparsity is very high. — [arXiv 1806.00512](https://arxiv.org/pdf/1806.00512)
- SparseProp (2023) gives sparse backprop kernels for *weight* sparsity on CPUs. The authors say GPU 2:4 structured-sparsity speedups "tend to be minimal". — [arXiv 2302.04852](https://arxiv.org/pdf/2302.04852.pdf)
- The closest measured GPU wall-clock result I found is not ReLU-specific. A 2026 EACL student-workshop paper sparsifies the backward error signal in linear layers using a Triton kernel on an A100. It reports about 2.15x backward-pass speedup for BERT-base on GLUE. This is for transformer linear layers, not convolutions. — [ACL Anthology preview](https://preview.aclanthology.org/ingest-eacl/2026.eacl-srw.31.pdf)
- The Spartan (TPDS 2021) framework targets ReLU sparsity in GPU training in both passes, but through a software/microarchitecture co-design. I did not extract measured stock-GPU numbers from it. — [Glasgow PDF](https://www.dcs.gla.ac.uk/~josecr/pub/2021_tpds.pdf)

### Inferences
- With 40-50% nonzero activations, unstructured activation sparsity is not a practical way to speed up the forward pass on a stock GPU. The 8.1 ms forward pass would not shrink from cuDNN dense convolutions. Top-k or k-WTA would also add a sort/threshold kernel per layer.
- A local or feedback-alignment rule gains no special advantage here for the forward pass. One possible exception: the KP/FA backward pass multiplies the error by a fixed or slowly changing feedback matrix B, and the error is masked by ReLU'(a). If BN were moved or removed, a very sparse masked error could be gathered into a smaller dense GEMM. That is the same situation as in BP, and it is unproven on GPUs (my inference).

### Gaps
- I found no paper reporting measured GPU wall-clock for CNN *training* with Hoyer, FATReLU, top-k or k-WTA. k-WTA papers I know of report accuracy and robustness, not speed; I did not verify any timing claims for them.
- The exact speedup tables in Kurtz et al. (CPU inference) were not extracted.

## Q2. Progressive resizing / lower resolution early in training, fast CIFAR recipes, mixed precision and channels_last

### Takeaway
These are the measured, GPU-friendly wins. Lower resolution early in training, mixed precision with channels_last memory layout, and the full set of tricks in fast CIFAR recipes all give real wall-clock gains with small or no accuracy loss. For CIFAR-scale 32x32 inputs, the largest single wins in the published recipes come from smaller or better-designed networks, fewer epochs and fp16/bf16 with tensor cores, not from resizing.

### Cited Findings
- **airbench (Keller Jordan)** runs on a single NVIDIA A100 (400 W) with torch 2.4.1. Reported times: 94.01% CIFAR-10 in 2.59 s (0.29 PFLOPs, `airbench94_muon.py`, Muon optimizer); 3.09 s for the compiled legacy script; 3.83 s for the plain legacy script; 95.01% in 10.4 s (1.4 PFLOPs); 96.00% in 27.3 s (3.1 PFLOPs, with a form of data filtering); 96.03% in 34.7 s for legacy. For comparison, a standard ResNet-18 reaches 96.0% in about 7 minutes (32.3 PFLOPs). — [GitHub airbench](https://github.com/KellerJordan/cifar10-airbench)
- The airbench paper ("94% on CIFAR-10 in 3.29 Seconds on a Single GPU") reports 94% in 3.29 s, 95% in 10.4 s and 96% in 46.3 s on one A100. It introduces derandomized ("alternating") horizontal-flip augmentation, which beats random flipping in every case where flipping helps. It also states that the Myrtle-derived ResNet baseline ran in 26 V100-seconds, and that the winning DAWNBench entry reached 94% in 10 s on 8 V100s. — [arXiv 2404.00498](https://arxiv.org/html/2404.00498v1)
- **Myrtle.ai / David Page ("How to train your ResNet").** On the DAWNBench leaderboard, the Custom ResNet-9 (Nov 2018) reached 94.08% in 1 min 15 s on a V100 (AWS p3.2xlarge). — [Stanford DAWNBench](https://dawn.cs.stanford.edu/benchmark/CIFAR10/train.html); about 79 s per [Lambda](https://lambda.ai/blog/resnet9-train-to-94-cifar10-accuracy-in-100-seconds). The later blog series reached 26 s. — [Johan Wind](https://johanwind.github.io/2022/12/28/cifar_94.html); [arXiv 2404.00498](https://arxiv.org/html/2404.00498v1). Myrtle's own blog pages returned 404 when fetched, so the per-technique breakdown is not verified here.
- **Progressive resizing, FFCV (CVPR 2023).** ResNet-50/ImageNet trains at 160 px and raises resolution to 192 px 75% of the way through, combined with test-time resolution increase and other tricks. FFCV reports the same accuracy as the best baselines in about half the time, and 75% top-1 in under 20 minutes on one 8xA100 machine. I found no ablation isolating the contribution of resizing alone. — [arXiv 2306.12517](https://arxiv.org/pdf/2306.12517); [CVPR PDF](https://openaccess.thecvf.com/content/CVPR2023/papers/Leclerc_FFCV_Accelerating_Training_by_Removing_Data_Bottlenecks_CVPR_2023_paper.pdf)
- **MosaicML Composer progressive resizing.** Defaults are `initial_scale=0.5` and `finetune_fraction=0.2`, so the last 20% of epochs run at full size. Composer claims a wall-clock improvement for ResNets on ImageNet with "negligible" accuracy effect. The CIFAR-10 effect "depends on dataset/architecture". Caveats: early epochs can become data-loader-bound, and the network must accept variable input sizes. — [Composer method card](https://docs.mosaicml.com/projects/composer/en/v0.3.0/method_cards/progressive_resizing_vision.html). Mosaic's full ResNet recipe reports 78.4% on 8xA100 in under an hour. — [Databricks blog](https://www.databricks.com/blog/mosaic-resnet)
- **channels_last + AMP.** The PyTorch memory-format tutorial reports over 22% gain for ResNet-50 with channels_last vs contiguous layout, both under AMP. fastai quotes 8-35% across models on a V100. The gains are largest on tensor cores at fp16 and are not expected in pure FP32. — [PyTorch tutorial](https://docs.pytorch.org/tutorials/_sources/intermediate/memory_format_tutorial.rst.txt); [fastai docs](https://docs.fast.ai/callback.channelslast.html)
- One PyTorch forum report found AMP *slower* than FP32 for a conv layer in default (NCHW) layout, because of internal permutations. Switching to channels_last fixed it. — [PyTorch forum](https://discuss.pytorch.org/t/2x-faster-training-than-default-precision-when-model-is-just-3-linear-layer-but-when-the-model-is-just-1-conv-layer-mixed-precision-training-is-slower-than-default-precision/131291)
- NVIDIA's AMP overview page (marketing-level, no CIFAR VGG number extracted). — [NVIDIA blog](https://developer.nvidia.com/blog/automatic-mixed-precision-the-turbo-charging-feature-for-faster-ai/)

### Inferences
- For our 24 ms VGG8B step, bf16/fp16 autocast plus channels_last is the most likely single change to cut both forward and backward time on any recent NVIDIA GPU. The KP feedback matmul (error x B) and its update are ordinary GEMMs/convolutions, so they benefit just as BP's backward does. The KP-vs-BP gap should stay about the same.
- Progressive resizing at 32x32 CIFAR has little room (e.g., 16->24->32 px). It would mostly help early epochs. VGG8B's average-pooling and fc1024 layer must handle variable spatial size, or the run must use a fixed final resolution.
- Where a local rule *could* do better than BP: with local losses (predsim-style), each layer's update does not wait for the layers above. That makes per-layer or per-stage choices (e.g., training the early, expensive high-resolution layers at lower resolution or fewer steps, or freezing them early) easier than in BP. KP still uses a global error signal, so this applies to local-loss variants, not to KP itself. This is not a reported result.

### Gaps
- I did not verify airbench's internal list of tricks (fp16 vs bf16, channels_last, whitening init, lookahead/EMA, TTA, label smoothing) or their per-trick timing ablations. The repo README fetch did not list them, and I did not read the paper body.
- I found no published progressive-resizing result specific to CIFAR VGG8B-type networks with a measured speedup.

## Q3. Published time / energy / FLOPs-to-accuracy for DFA, local learning, Forward-Forward, PEPITA, and 2023-2026 energy comparisons with backprop

### Takeaway
Few hard numbers exist, and almost none are true time-to-target-accuracy measurements on CIFAR CNNs. The best measured GPU energy study (Spyra and coauthors, 2025, A100, NVML) finds that Forward-Forward (FF) and CaFo cost *more* time and energy than BP. The one forward-only rule that beat BP (Mono-Forward) did so on MLPs only. Optical DFA gives a modest per-sample energy saving at very large fully connected scale. I found no published GPU wall-clock or energy comparison for FA, KP or sign-symmetry against BP.

### Cited Findings
**Spyra & Dzwinel (arXiv 2511.01061, Nov 2025) and Spyra (arXiv 2509.19063, Sep 2025).** Setup: A100-SXM4-40GB, PyTorch 2.4.0, CUDA 12.4. Energy and peak memory come from NVML; time is total wall-clock under early stopping, **not time-to-target**. Optuna tuned hyperparameters. — [arXiv 2511.01061](https://arxiv.org/html/2511.01061v1); [arXiv 2509.19063](https://arxiv.org/html/2509.19063v1)
- FF vs BP, Fashion-MNIST 4x2000 MLP: FF reached 89.63% in 574.6 s using 14.28 Wh; BP reached 88.88% in 43.09 s using 1.48 Wh. That is about 13x the time and 9.6x the energy for FF.
- FF on MNIST: 3x1000 used +342% time and +340% energy; 4x2000 used +305% time and +237% energy, at about equal accuracy.
- Mono-Forward (MF) vs BP, CIFAR-10 3x2000 MLP: MF reached 62.34% in 177.7 s using 3.17 Wh; BP reached 61.13% in 268.45 s using 5.35 Wh. MF used -34% time and -41% energy.
- MF on CIFAR-100 MLP: +0.37 pp accuracy, -1.3% time, -12.5% energy.
- CaFo on a 3-block CNN (32/128/512 channels), CIFAR-10. The DFA-CE variant lost 1.72 pp accuracy and used +287% time and +302% energy. The Rand-CE variant lost 13.23 pp, used -3% time and -19% energy.
- CaFo on CIFAR-100: DFA-CE lost 4.43 pp and used +557% time and +577% energy. Rand-CE lost 11.44 pp and used +246% time.
- No standalone DFA, FA or KP baseline appears in these papers.

**Hinton (2022), Forward-Forward.** The paper states that FF is "somewhat slower than backpropagation" and unlikely to replace it where power is not a concern. No wall-clock table is given. — [arXiv 2212.13345](https://ar5iv.labs.arxiv.org/html/2212.13345)

**Optical DFA (Wang, Müller, Filipovich, Launay et al., arXiv 2409.12965, 2024).** All of the following are *measured* unless marked as projected. — [arXiv 2409.12965](https://arxiv.org/html/2409.12965v2)
- The optical processing unit (OPU) averages 27.1 W. The host computer averages 474.2 W during training and 76.7 W while waiting on the OPU.
- Energy per sample for a 100-layer, 4200-wide fully connected network: BP 26.1 J, DFA 21.6 J, optical DFA (ODFA) 19.6 J. The authors call ODFA's advantage "modest".
- At 96 layers x 3080 neurons: BP took 13.39 ms/sample vs ODFA 13.09 ms/sample. BP was slowed by reaching the GPU memory limit. With offloading, ODFA stayed faster up to 2.7 B parameters.
- A language-model run reportedly took about 20 h with ODFA vs about 2 h with BP. The fetched text was ambiguous here, so verify this figure before using it.
- *Projected:* up to 1500 TeraOPS under 30 W, and about a 24% training-time reduction at very large scale.
- No CIFAR results. Vision results are ClimateBench and MNIST.

**Light-in-the-loop (Launay et al., 2020).** Optical DFA trained an MNIST-scale network, and the photonic part is used only for the feedback projection. I found no energy-per-step number versus GPU BP. — [arXiv 2006.01475](https://arxiv.org/pdf/2006.01475)

**DFA Scales (Launay et al., NeurIPS 2020).** The paper motivates DFA by its parallel backward pass, where all layer updates can be computed at once. It reports performance "close to fine-tuned backpropagation" across many architectures. I found no wall-clock or FLOPs comparison on GPUs. — [arXiv 2006.12878](https://arxiv.org/pdf/2006.12878); [NeurIPS reviews](https://proceedings.neurips.cc/paper/2020/file/69d1fc78dbda242c43ad6590368912d4-Review.html)

**Nøkland & Eidnes (ICML 2019), local error signals / predsim.** The paper reports no timing. Test errors (%) for VGG8B, trained 400 epochs, single run each: — [arXiv 1901.06656](https://arxiv.org/pdf/1901.06656v1); [PMLR](https://proceedings.mlr.press/v97/nokland19a.html)

| VGG8B | BP (global) | pred | sim | predsim | predsim-bio (no BP) |
|---|---|---|---|---|---|
| CIFAR-10 | 5.99 | 8.40 | 7.16 | 5.58 | 9.02 |
| CIFAR-100 | 26.2 | 29.3 | 32.6 | 24.1 | — |

- VGG8B on CIFAR-10 has 8.9M parameters. With 2x width, predsim-bio reaches 7.80% error, and the 11B(3x)+cutout predsim model reaches 3.60%.
- The paper *claims*, without measuring, that local losses can reduce memory and training time and allow model/data parallelism. Its training curves show that BP reduces training error faster than the local losses.

**Belilovsky et al., Decoupled Greedy Learning (ICML 2020).** — [arXiv 1901.08164](https://ar5iv.labs.arxiv.org/html/1901.08164); [PMLR](https://proceedings.mlr.press/v119/belilovsky20a.html)
- Accuracy is comparable to BP: on CIFAR-10 ResNet-110 (K=2), BP 93.53, DGL 93.5. On ImageNet, VGG-13 BP 66.6 vs DGL (K=4) 67.8; ResNet-152 BP 74.4 vs DGL (K=2) 74.5 top-1.
- Wall-clock is reported only against DDG on multiple GPUs: DGL was about 5% faster at K=2 and 18% faster at K=4. DDG at K=4 was about 2.3x faster than BP on the same hardware. The paper does not state a direct DGL vs BP figure; combining these gives about 2.7x, which is my inference.
- Memory: ResNet-152 DGL (K=2) fits 38% more samples on a 16 GB GPU.

**InfoPro (Wang et al., ICLR 2021).** InfoPro uses less than 40% of BP's memory at competitive accuracy. For ResNet-101 with K=2, the overhead is about 5.7% in theory and about 11.7% in wall-clock. The scale of that table (likely ImageNet) is unconfirmed. On CIFAR-10 ResNet-110, a later comparison lists 9.27 GB memory for BP vs 3.98 GB for InfoPro. — [arXiv 2101.10832](https://arxiv.org/pdf/2101.10832); [AugLocal supp., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/4aed772da3e13359740f345c809c2409-Supplementary-Conference.pdf)

**PEPITA.** I found no FLOPs or wall-clock-to-accuracy comparison.
- Activation memory for PEPITA is about equal to BP; MEMPEPITA reduces it by 50-94%. — [MDPI Electronics 13(2):402](https://mdpi.com/2079-9292/13/2/402)
- On MLCommons-Tiny, a memory-efficient PEPITA uses about 1/3 less total RAM for about 1/3 more compute. — [COINS 2023](https://aminer.org/pub/64f561663fda6d7f06f1c4b2/suitability-of-forward-forward-and-pepita-learning-to-mlcommons-tiny-benchmarks)
- A Lund paper reports forward-pass memory of about 15 MB for PEPITA, 16 MB for FF and 54 MB for BP. — [Lund PDF](https://lucris.lub.lu.se/ws/files/227840737/paper.pdf)
- PEPITA is theoretically related to FA and to FF with top-down feedback. — [arXiv 2302.05440](https://arxiv.org/abs/2302.05440v1)

**FA, sign-symmetry and KP.** Published work reports accuracy only. Liao et al. and Akrout et al. (2019) show KP and weight mirrors close to BP on ImageNet, with FA and sign-symmetry worse. I found no GPU timing or energy measurement. — [Akrout et al. NeurIPS 2019](https://papers.NeurIPS.cc/paper_files/paper/2019/file/f387624df552cea2f369918c5e1e12bc-Paper.pdf); [arXiv 2405.20594](https://arxiv.org/html/2405.20594v1)

### Inferences
- In all measured GPU studies, the dominant factor is how many epochs each rule needs to converge, not the per-step cost. FF and CaFo lose mainly through slow convergence. Our own per-step numbers (KP 24.3 ms vs BP 24.2 ms) put KP at per-step parity, so KP's energy-to-accuracy will be set almost entirely by its epochs-to-target relative to BP.
- Nøkland's VGG8B curves (BP's training error falls faster) suggest that local losses would need *more* epochs than BP, even when the final test error is better. This is a qualitative reading of their Figure 2.

### Gaps
- I found no published time-to-target-accuracy or energy-to-accuracy result for DFA, FA, KP or sign-symmetry vs BP on CIFAR CNNs on GPUs.
- I did not find the absolute wall-clock numbers behind "DFA Scales" (2020), if any exist.
- InfoPro's CIFAR wall-clock overhead (the 214.6% value in the AugLocal table) could not be matched to a method.
- I did not read the 2507.06461 binary stochastic FF energy estimates.

## Q4. Does removing backward locking (local losses, DFA) give single-GPU speedups?

### Takeaway
I found no paper reporting a measured single-GPU wall-clock speedup from removing backward locking. Reported speedups need multiple GPUs (model or pipeline parallelism: about 2.3-2.7x with 4 GPUs for DDG/DGL). On one GPU, local losses add auxiliary-head compute, with a reported overhead of about 6-12% for InfoPro. The single-GPU gain is memory: more samples fit per batch, and less activation memory is needed.

### Cited Findings
- DGL / DDG speedups are multi-GPU only (K=2 and K=4 split across GPUs). The paper reports no single-GPU speed measurement; its single-GPU benefit is 38% more samples on 16 GB. — [arXiv 1901.08164](https://ar5iv.labs.arxiv.org/html/1901.08164)
- A survey statement: DDG unlocks only the backward pass, giving about 2x speedup with 4 GPUs. — [arXiv 2106.06401](https://ar5iv.arxiv.org/html/2106.06401)
- Nøkland & Eidnes claim, without measuring, that weights can be updated during the forward pass and activations freed early. They give no timing. — [arXiv 1901.06656](https://arxiv.org/pdf/1901.06656v1)
- InfoPro (K=2): about 5.7% theoretical and about 11.7% wall-clock compute overhead, and less than 40% of BP's memory. — [arXiv 2101.10832](https://arxiv.org/pdf/2101.10832)
- In the optical DFA work, the only "faster than BP" result on electronic hardware came from BP hitting GPU memory limits at very large FC scale (13.39 vs 13.09 ms/sample), not from parallelism. — [arXiv 2409.12965](https://arxiv.org/html/2409.12965v2)
- The CaFo DFA-CE variant on a small CIFAR CNN was 3-6x *slower* in total time than BP on an A100. — [arXiv 2511.01061](https://arxiv.org/html/2511.01061v1)

### Inferences
- On one GPU, kernels from different layers already run one after another, and a VGG8B-sized model with a reasonable batch size fills the GPU. Unlocking therefore cannot overlap work unless separate CUDA streams run layers on *different* minibatches (pipelining). That is not reported for single-GPU feedback-alignment work.
- What does carry over to one GPU: a local rule can free each layer's activations right after its update. This allows larger batches or avoids recomputation, and it lowers memory traffic. For our KP rule, which still uses a global error, this does not apply, because KP keeps the activations needed for its backward pass just as BP does.

### Gaps
- I found no measured single-GPU, multi-stream pipelined local-learning benchmark.
