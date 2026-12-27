# Cutting backward-pass compute in CNN training for feedback-alignment / Kolen-Pollack rules on ordinary GPUs

Context: VGG8B on CIFAR-10, batch 128. Backward is 15.5 ms of 24.3 ms per step. Conv2d backward (weight-gradient correlation plus transposed-conv feedback through B) is 11.4 ms, which is 73% of the backward pass. Backprop's backward is 16.2 ms. A conv layer's backward does two dense convolutions of about the same cost as its forward: (a) the weight gradient dW = corr(input, error) and (b) the input error, which in FA/KP is a transposed conv with B instead of W. Any technique has to shrink (a), (b), or the number of layers that run them.

Labels used below. "FA-only": possible only because the rule does not need the exact gradient or W^T. "FA-easier": works for backprop too, but FA/KP tolerates it better or makes it simpler. "Same": no real difference between FA and backprop.

## Q1. Low-precision or quantized feedback (bf16/fp16 B and error, sign-only feedback, binary/ternary error signals)

### Takeaway
The only option here that gives a real wall-clock gain on a generic GPU is running the whole backward pass (B, errors, weight gradients) in fp16/bf16 autocast with Tensor Cores and channels_last. Sign-only or binary B saves memory and bandwidth but runs no faster through cuDNN, because the transposed conv still runs as a dense float conv. Sign-symmetry and binary-B accuracy results are mixed and do not reliably stay within 0.5 points on deep CNNs.

### Cited Findings
- PyTorch's native AMP (torch.cuda.amp, now torch.autocast) gives "a healthy speedup" for training on NVIDIA Tensor Core GPUs, especially A100 (Ampere). The blog post gives no conv-backward-specific number. — [PyTorch blog: Accelerating training on NVIDIA GPUs with PyTorch AMP](https://pytorch.org/blog/accelerating-training-on-nvidia-gpus-with-pytorch-automatic-mixed-precision/)
- The PyTorch memory-format tutorial reports "over 22% performance gains" from channels_last over contiguous format, both runs using AMP. The biggest gains are on Tensor Core hardware in float16. Conv and BatchNorm with cuDNN >= 7.6 support channels_last. — [PyTorch channels_last tutorial](https://pytorch.org/tutorials/intermediate/memory_format_tutorial.html)
- cuDNN may still pick a non-Tensor-Core algorithm if its heuristics expect that to be faster for the conv shape (reported on T4), so a profiler check is needed. — [pytorch/pytorch issue #42311](https://github.com/pytorch/pytorch/issues/42311)
- Using channels_last with unsupported ops causes repeated layout conversions ("channel thrashing") that can erase the gain. — [fast.ai ChannelsLast docs](https://docs.fast.ai/callback.channelslast.html)
- Banner et al. (NeurIPS 2018) quantize activations, weights and layer gradients to 8 bits, keep the final weight-gradient step in higher precision, and handle BatchNorm specially (Range BN). They report that 16-bit is enough for most training and naive 8-bit degrades badly, but their 8-bit scheme trains without accuracy loss. This is backprop, not FA. — [Banner et al., Scalable Methods for 8-bit Training of Neural Networks](https://arxiv.org/abs/1805.11046)
- Sign-symmetry (feedback = sign(W) times a fixed magnitude) on ImageNet: Xiao, Chen, Liao and Poggio report performance close to backprop with ResNet-18 and AlexNet, far better than plain FA. — [Xiao et al. 2018, Biologically-plausible learning algorithms can scale to large datasets](https://arxiv.org/abs/1811.03567)
- Conflicting result: Akrout et al. report ResNet-18 ImageNet top-1 error of 30.1% (backprop), 29.2% (Kolen-Pollack), 30.2% (weight mirrors), 39.2% (sign-symmetry) and 97.4% (plain FA). They note that where BatchNorm sits relative to ReLU can change sign-symmetry's results. — [Akrout et al. 2019, Deep Learning without Weight Transport](https://arxiv.org/abs/1904.05391)
- Han and Yoo's binary DFA (BDFA): feedback weights restricted to +1/-1, which cuts feedback-weight storage by 96.9% versus fp32. Conv layers keep backprop; only the three FC layers use DFA/BDFA. CIFAR-10 top-1 without augmentation: BP 81.11, CDFA 88.68, CBDFA 89.39. With augmentation (Table 2): BP 87.97, CBDFA 90.13. The baseline is weak (no augmentation, small LR), and the paper reports no measured speed or energy figures. — [Han & Yoo 2019, Efficient CNN Training with Direct Feedback Alignment](https://arxiv.org/abs/1901.01986)
- EfficientGrad uses sign-symmetric feedback plus stochastic pruning of error gradients on ResNet-18/CIFAR-10. It claims "negligible" accuracy loss but gives no exact BP comparison. Its speed and energy gains (2.44x throughput, 0.48x power vs an EyerissV2 model, "5x" energy efficiency) come from a simulated custom 14 nm accelerator, not a GPU. The authors also note that binary random feedback and sign-only feedback "degrade in terms of accuracy for deep CNNs". — [Gradient-pruned Sign-symmetric Feedback Alignment (EfficientGrad)](https://arxiv.org/abs/2103.02889)
- In Nøkland and Eidnes's backprop-free local-loss variant, the pred loss sends a feedback-alignment signal that predicts a binarized random projection of the target. — [Nøkland & Eidnes 2019, Training Neural Networks with Local Error Signals](https://arxiv.org/abs/1901.06656)

### Inferences
- bf16/fp16 autocast over the whole step is "Same" in kind but "FA-easier" in practice. In FA, B is fixed, so storing it in bf16 adds no drift, and the error is already approximate, so rounding error matters less. For KP, B is updated with the same weight-decay and gradient terms as W, so keeping an fp32 master copy of B like W's is enough. On a Tensor Core GPU this is the single largest generic lever. It speeds up both conv-backward kernels (weight gradient and transposed conv) as well as the forward pass. The likely gain is on the order of 1.5–2x for the conv part, but I have no measured VGG8B number, so this needs our own benchmark.
- Sign-only B ("FA-only") saves memory but not time on GPUs, because cuDNN has no 1-bit conv. Its value here is accuracy-neutral simplicity at best. Given the Akrout result (39.2% vs 29.2% for KP), switching KP to sign-symmetry is likely to cost more than 0.5 points.
- Ternary or binary error signals ("FA-easier") likewise need int or bit kernels to pay off. With dense cuDNN they only change the values, not the cost.

### Gaps
- I found no paper that measures GPU wall-clock for FA or KP with bf16 feedback, and no paper on ternary-quantized error signals combined with FA on CIFAR-10 CNNs.
- I found no primary source giving a measured AMP speedup specifically for conv weight-gradient and transposed-conv kernels on VGG-style CIFAR nets.

## Q2. Sparse error signals (meProp top-k, sparse backprop, dropping small error entries) and whether they speed up dense-kernel GPUs

### Takeaway
Activation-gradient sparsification keeps CIFAR-10 accuracy within about 0.5 points at 70–90% sparsity in several papers. But every reported speedup comes from CPU sparse kernels, custom accelerators, or FLOP counts. With dense cuDNN on a GPU, unstructured sparsity in the error gives no speedup. Only structured versions, where the same channels are dropped across the whole batch so the conv can be run on a smaller dense tensor, could help on generic GPUs.

### Cited Findings
- meProp keeps the top-k entries of the output gradient in each layer. The authors report updating only 1–4% of weights per backward pass with no extra iterations and slightly better accuracy (MLP and LSTM tasks). — [Sun et al. 2017, meProp (ICML)](https://arxiv.org/abs/1706.06197)
- The meProp repository says that GPU speedups required unifying the top-k pattern across the minibatch. The per-example pattern would need sparse matrix multiplication. — [meProp GitHub](https://github.com/jklj077/meProp)
- meProp-CNN applies top-k (5–10%) to the backward pass of the conv layers of a small MNIST CNN. Accuracy matches or slightly beats baseline (for example, 99.28% → 99.38% with BN at 5%). The paper reports no measured wall-clock speedup, and notes that conv weight gradients are less sparse than in MLPs, so any benefit depends on sparse ops. — [Wei et al. 2017, Minimal Effort Back Propagation for CNNs](https://arxiv.org/abs/1709.05804)
- Ye et al. (ECCV 2020) stochastically prune activation gradients: values below a threshold τ (derived from a normal fit) become 0 or ±τ at random, which keeps the expected value unbiased. CIFAR-10 accuracy changes at 70–99% pruning: ResNet-18 −0.13 to +0.19; ResNet-34/50 all positive; AlexNet −0.84 at 99%; ResNet-152 −1.86 at 99%. The reported "up to 5.92x" backward speedup is CPU wall-clock (Raspberry Pi 4B, single thread, AlexNet conv backward). On an Intel Xeon it was 1.71–3.99x. It relies on sparse-times-dense matmul through modified Caffe im2col and MKL, not GPU. — [Ye et al. 2020, Accelerating CNN Training by Pruning Activation Gradients](https://arxiv.org/abs/1908.00173)
- ReSprop reuses about 90% of gradients from the previous iteration and computes only the change sparsely. It reports about 10x less backward computation on CIFAR-10/100 and ImageNet with under 1.1% accuracy loss, which corresponds to a 2.7x overall training speedup in computation. The authors state the fine-grained sparsity "runs poorly on GPUs" and built a custom sparse conv accelerator (GSCN), which gives 8.0x/7.2x backward speedup on ResNet34/VGG16 relative to a GTX 1080 Ti. — [Goli & Aamodt, ReSprop (CVPR 2020)](https://openaccess.thecvf.com/content_CVPR_2020/html/Goli_ReSprop_Reuse_Sparsified_Backpropagation_CVPR_2020_paper.html)
- E2-Train's predictive sign gradient (PSG) estimates the gradient sign from low-bit predictors, because plain SignSGD still computes full gradients and saves no energy. Energy figures are modelled for edge hardware. — [Wang et al. 2019, E2-Train (NeurIPS)](https://arxiv.org/abs/1910.13349)
- Crafton et al. use a very sparse DFA feedback matrix. They report a small accuracy drop, orders of magnitude less data movement, and 2x fewer multiply-accumulates than backprop. DFA is competitive with backprop on CNNs only when the conv layers are transferred and the FC layers are trained with DFA. — [Crafton et al. 2019, DFA with Sparse Connections (Frontiers in Neuroscience)](https://www.frontiersin.org/articles/10.3389/fnins.2019.00525)

### Inferences
- Unstructured error sparsity is "Same" for FA and backprop in terms of GPU speed: no gain with dense kernels.
- A structured version is "FA-easier". For example, compute the feedback only for the top-k output channels chosen across the whole batch, then slice B and the error tensor and run a smaller dense conv. FA and KP already tolerate a biased error direction, and KP's update of B can be restricted to the same channels at no extra cost. I found no paper measuring this on GPU.
- A sparse B, as in Crafton et al., is "FA-only". With channel-block sparsity (zeroing whole input/output channel groups of B) it turns into a smaller dense conv. It would only reduce the transposed-conv half of the conv backward, not the weight-gradient half.

### Gaps
- I found no GPU wall-clock measurement for structured (batch-unified, channel-level) top-k error sparsification in CNNs.
- ReSprop's "2.7x" is ambiguous in the abstract (computation-based versus measured). I did not read the full paper.

## Q3. Skipping work: FreezeOut, layer freezing, updating early layers less often, AutoFreeze, Egeria, stochastic mini-batch dropping

### Takeaway
Freezing converged early layers is the most GPU-friendly way to skip work, since frozen layers run no backward at all. Reported wall-clock savings are about 20% (FreezeOut on ResNets, none on VGG) to 19–43% (Egeria), with accuracy roughly kept. FA/KP has a structural advantage: a frozen layer does not need to receive an error, so the feedback transposed conv into it and below it can be dropped. Backprop gets the same benefit only when every layer below is also frozen.

### Cited Findings
- FreezeOut anneals each layer's learning rate to zero on a schedule, starting from the first layer. After that the layer is put in inference mode and removed from the backward pass. The abstract reports about a 20% speedup with no accuracy loss for ResNets, up to 20% with up to 3% relative error increase for DenseNets, and no improvement for VGG. The speedups are computed analytically. The authors say this is accurate for the cubic schedule and underestimates the linear one. The repository notes that speedups near 10% show no noticeable accuracy loss. — [Brock et al. 2017, FreezeOut](https://arxiv.org/abs/1706.04983); [FreezeOut GitHub](https://github.com/ajbrock/FreezeOut)
- Egeria (EuroSys 2023) uses a quantized reference model to estimate how much each layer is still learning ("training plasticity") and freezes converged layers. This skips their backward compute and communication, and caches frozen-layer outputs to skip the forward pass too. It reports 19–43% training speedup over prior systems with no accuracy loss, and can unfreeze layers later, for example at LR decay. — [Wang et al., Egeria](https://arxiv.org/abs/2201.06227)
- AutoFreeze chooses which blocks to freeze during fine-tuning (NLP, BERT) based on gradient norms. It reports up to 2.55x single-GPU fine-tuning speedup with activation caching. This is fine-tuning, not training from scratch. — [Liu et al. 2021, AutoFreeze](https://arxiv.org/abs/2102.01386)
- SmartFRZ (authors' own comparison) reports up to 20.4% less time than AutoFreeze on MobileNetV2/CIFAR-10 and 24.7% less compute on VGG11/CIFAR-10 at similar accuracy. It says AutoFreeze has considerable overhead from computing L2 norms of all gradients. — [SmartFRZ 2024](https://arxiv.org/abs/2401.16720)
- E2-Train: stochastic mini-batch dropping (skip each minibatch with probability 0.5) and input-dependent selective layer update (each minibatch updates a different subset of layers). With PSG it reports over 90% and over 60% energy savings for ResNet-74/CIFAR-10 at about 2% and 1.2% top-1 loss, and over 84% savings with no degradation for ResNet-110/CIFAR-100. Reviewers flagged the accuracy loss. — [E2-Train (NeurIPS 2019)](https://papers.nips.cc/paper/2019/hash/663772ea088360f95bac3dc7ffb841be-Abstract.html)

### Inferences
- Freezing schedules are "FA-easier" for skipping the input-error convs. In backprop, freezing layer 3 still requires computing the error through layer 3 if layers 1–2 are still training. In FA/KP, the error into layer l is computed through B, and per-layer feedback paths such as DFA or local losses (Q4) remove the need to pass errors through frozen layers at all. With plain layer-by-layer FA (error passed down through B of each layer), the chain is the same as backprop, so freezing helps only from the bottom up, as in FreezeOut.
- FreezeOut showing no gain on VGG matters directly for VGG8B. In VGG the early layers are cheap in parameters but expensive in compute, and FreezeOut's measurement limits are noted above. An Egeria-style "freeze when converged" rule is more promising than a fixed schedule, but has not been tested on VGG8B.
- "Update early layers less often" (run the backward to layer l only every k-th step) is "FA-easier" for KP, because B's update rides on the same weight gradient. Skipping a step for W also skips it for B, so W and B stay matched.
- Mini-batch dropping is "Same" and mainly trades epochs for time. The E2-Train accuracy losses (1.2–2 points) are above the 0.5-point target.

### Gaps
- I found no published measured wall-clock freezing results for VGG-style nets on CIFAR-10 under FA or KP.
- I did not find a primary source applying stochastic depth to the backward pass only.

## Q4. Skipping the feedback transposed conv for some layers (DFA to early layers, local losses) and cheaper weight-gradient computation (lower precision, spatial subsampling, approximate gradients)

### Takeaway
Local losses are the strongest FA-compatible option and the most relevant to our setup. Nøkland and Eidnes, who defined VGG8B, report that layer-local predsim training beats global backprop on CIFAR-10 (5.58% vs 5.99% error). Since no error crosses between layers, the transposed conv for the input error disappears entirely, leaving only the weight-gradient conv plus a small local head. DFA to conv layers removes the same work but does not train conv layers well. For the weight gradient, sampling-based approximation (Adelman et al.) gave 1.33x measured GPU training speedup on CIFAR-10 at −0.28 points, but sampling only in the backward pass hurt accuracy on the larger model.

### Cited Findings
- VGG8B CIFAR-10 test error (Table 4): global backprop 5.99%, pred loss 8.40%, sim loss 7.16%, predsim 5.58%. Backprop-free variants (Table 5), which use feedback alignment in the pred loss: pred-bpf 9.80%, sim-bpf 13.39%, predsim-bpf 9.02%, VGG8B(2x) predsim-bpf 7.80%. The paper argues that local losses remove backward locking (weights can update during the forward pass, so activations need not be stored). It gives no measured compute or time savings. — [Nøkland & Eidnes 2019](https://arxiv.org/abs/1901.06656)
- Han and Yoo keep backprop in the conv layers and use DFA only for FC layers. Crafton et al. find DFA competitive only when conv layers are transferred, so DFA does not train conv layers well. — [Han & Yoo 2019](https://arxiv.org/abs/1901.01986); [Crafton et al. 2019](https://www.frontiersin.org/articles/10.3389/fnins.2019.00525)
- Akrout et al.: plain FA reaches 97.4% top-1 error on ResNet-18/ImageNet, while KP reaches 29.2% (backprop 30.1%). Random fixed feedback without alignment fails on deep CNNs. — [Akrout et al. 2019](https://arxiv.org/abs/1904.05391)
- A 2026 analysis of direct Kolen-Pollack (DKP, KP-style learned feedback sent directly from the output) finds that its alignment with the BP gradient is positive, but convergence is slow and the alignment gets worse the further a layer is from the output. — [Accelerated Predictive Coding Networks via Direct Kolen-Pollack Feedback Alignment](https://arxiv.org/abs/2602.15571)
- Adelman et al. (NeurIPS 2021) approximate matmuls and convs by column-row sampling (CRS) with top-k variants, keeping tensor shapes so standard frameworks work. Measured results: WRN-28-10 on CIFAR-10 (one V100), 50% compute reduction, 95.89% vs 96.17% (−0.28), 1.33x wall-clock. ResNet-50 on ImageNet, 6.5% reduction, +0.03, 1.04x. ResNet-152 on ImageNet, 40% reduction, −1.21, 1.16x (1.37x on 8 nodes counting communication). Sampling only in the backward pass worked for small MNIST models (down to 10% of backward compute) but lost accuracy on WRN-28-10, so the CIFAR results sample both passes the same way. — [Adelman et al., Faster Neural Network Training with Approximate Tensor Operations](https://arxiv.org/abs/1805.08079)
- Banner et al. keep the weight-gradient computation in higher precision than the layer gradients, because that step is the most sensitive to quantization. — [Banner et al. 2018](https://arxiv.org/abs/1805.11046)

### Inferences
- Local losses are "FA-only" in the sense of removing inter-layer feedback, and are the best fit for VGG8B. Strictly they are a different rule from KP: each layer gets its error from a local head, not from B. They can be combined with KP or FA inside each head. Per conv layer, the backward drops to one weight-gradient conv plus the local head's backward. That could cut our 11.4 ms conv-backward roughly toward the weight-gradient half, minus the head cost (predsim adds a pooled linear classifier and a similarity matrix per layer). It also allows early layers to update while later layers are still running forward. This estimate is not measured.
- A hybrid ("FA-only") is possible: KP feedback for the last few layers plus local losses or a DKP-style direct projection for the early layers. Each early layer then skips its transposed conv. The DKP alignment-decay finding suggests the direct path is weakest exactly in the early layers, so local losses look safer than DFA there.
- Weight-gradient approximation is "Same" for backprop and FA. The weight-gradient conv cannot be skipped by any rule that updates W. In KP the B update reuses ΔW, so cheapening ΔW also cheapens the B update at no extra cost. Spatial subsampling of the weight-gradient correlation (using a random subset of output positions, rescaled) is a structured special case of CRS that runs as a smaller dense conv. The Adelman result suggests it should be applied with matching forward sampling, or only to layers with many channels.
- Computing the weight gradient in bf16 with fp32 accumulation (the cuDNN default under autocast) is generic. Banner's finding suggests not pushing the weight gradient below 16 bits.

### Gaps
- No paper measures GPU time for local-loss VGG8B against backprop or FA. All savings claims are qualitative.
- I found no primary source on spatially subsampled conv weight gradients specifically (separate from general CRS) with CIFAR-10 accuracy.

## Q5. Which techniques keep CIFAR-10 accuracy within ~0.5 points

### Takeaway
Within 0.5 points with some published evidence: fp16/bf16 autocast (no FA-specific evidence), local predsim losses on VGG8B (better than backprop), activation-gradient pruning at 70–90% (but no GPU speedup), CRS approximation at 50% compute on WRN-28-10 (−0.28, 1.33x measured on GPU), conservative freezing (around 10% FreezeOut-style savings, or Egeria). Not within 0.5 points, or unproven: sign-symmetry and binary B on deep CNNs, DFA into conv layers, E2-Train's combined scheme (−1.2 to −2), backprop-free local losses (9.02% vs 5.99%), aggressive CRS (−1.21 on ImageNet).

### Cited Findings
- Predsim VGG8B 5.58% vs backprop 5.99% CIFAR-10 error. — [Nøkland & Eidnes 2019](https://arxiv.org/abs/1901.06656)
- CRS approximation: −0.28 points at 50% compute reduction, 1.33x on V100 (WRN-28-10, CIFAR-10). — [Adelman et al.](https://arxiv.org/abs/1805.08079)
- Stochastic activation-gradient pruning: ResNet-18/34/50 within ±0.42 at 70–99% pruning; ResNet-152 −1.86 at 99%. — [Ye et al. 2020](https://arxiv.org/abs/1908.00173)
- FreezeOut: no loss on ResNets at about 20% (analytical) speedup; no gain on VGG. — [Brock et al. 2017](https://arxiv.org/abs/1706.04983)
- Egeria: 19–43% speedup with no accuracy loss (vision and language models; not specifically CIFAR VGG). — [Egeria](https://arxiv.org/abs/2201.06227)
- E2-Train: 1.2–2 point loss on ResNet-74/CIFAR-10. — [E2-Train](https://arxiv.org/abs/1910.13349)
- Sign-symmetry: 9 points worse than KP on ResNet-18/ImageNet in Akrout et al., though close to backprop in Xiao et al. — [Akrout et al.](https://arxiv.org/abs/1904.05391); [Xiao et al.](https://arxiv.org/abs/1811.03567)

### Inferences
- Suggested order for our GPU, ranked by expected time-to-accuracy gain with accuracy risk: (1) bf16 autocast plus channels_last for the whole step, checking with the profiler that Tensor Core kernels are used. (2) Local losses or a KP/local hybrid that removes the transposed convs in early layers (FA-only advantage; on VGG8B the reported accuracy is better than backprop). (3) Egeria-style or conservative FreezeOut freezing of early layers. (4) Structured weight-gradient sampling (CRS) on wide layers, matched in the forward pass. Unstructured error sparsity and sign/binary feedback are not worth it on dense-kernel GPUs.
- Several of these gains do not depend on each other and could be combined. For example, bf16 speeds up whatever convs remain after local losses remove the transposed convs. No paper tests the combination.

### Gaps
- None of the published speedups were measured for an FA or KP rule on a GPU. All FA-specific speed claims are hardware-modelled (EfficientGrad, Crafton) or qualitative (Han & Yoo, Nøkland & Eidnes). Our own profiler is the only way to get real numbers.
- Reported speedups apply to training only. None of these sources give inference numbers that need to be kept separate. Egeria and AutoFreeze cache frozen-layer forward outputs, which is a training-time saving, not an inference one.
