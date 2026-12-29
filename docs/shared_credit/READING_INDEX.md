# Project reading index

Start with the [claim-by-claim references](REFERENCES.md) for the proposed method. This wider index preserves 171 external reading leads recovered from eight relevant project discussions. It includes papers, dataset pages, code, background analogies and methods that were tried or set aside. Some labels are short subject descriptions. A link here records what was discussed. It does not establish use in the pilot, publication status, a reproduced result or independent verification of every link.

The topic tags refer to the ResNet/H3 investigation, adaptive formulation, CNN/SNN audit, CNN alternatives, earlier CNN analysis, temporal dataset review, experiment planning and energy strategy. The index merges obvious PDF and landing-page duplicates and omits project-internal links, private discussion text and submission logistics. The record is limited to accessible messages and saved notes. For manuscript citations use the primary source, check the version and read the relevant passage.

## Earlier repository literature reviews

The following notes preserve further citations and the original questions. Their recommendations belong to their respective experiments.

- The continuous-rule reviews cover [games and sampling](../../ng_continuous/research/games_and_sampling.md), [KP integration](../../ng_continuous/research/kp_integrated.md), [efficient training](../../ng_continuous/research/efficient_training.md) and [neuroscience](../../ng_continuous/research/neuroscience.md).
- Earlier KP work covers [feedback alignment](../../research_notes/Faster%20Kolen%20Pollack%20training%20energy/fast_alignment.md), [cheaper backward operations](../../research_notes/Faster%20Kolen%20Pollack%20training%20energy/cheaper_backward.md), [forward costs](../../research_notes/Faster%20Kolen%20Pollack%20training%20energy/forward_and_energy_comparisons.md) and [the synthesis](../../reports/Faster%20Kolen%20Pollack%20training%20energy.md).
- Architecture reviews cover [plain CNNs and FA/KP](../../research_notes/CNN%20and%20SCNN%20architectures/plain_cnn_fa_kp.md), [spiking CNN learning](../../research_notes/CNN%20and%20SCNN%20architectures/scnn_local_rules.md) and [cost measurement](../../research_notes/CNN%20and%20SCNN%20architectures/energy_metrics_conv.md).
- The spiking CIFAR series covers [architecture](../../research_notes/SNN%20CIFAR%20accuracy%20without%20backprop/architecture.md), [depth](../../research_notes/SNN%20CIFAR%20accuracy%20without%20backprop/depth.md), [benchmarks](../../research_notes/SNN%20CIFAR%20accuracy%20without%20backprop/benchmarks.md) and [the synthesis](../../reports/SNN%20CIFAR%20accuracy%20without%20backprop.md).
- Cross-cutting notes cover [biology and energy](../../research_notes/Biology%20mechanisms%20for%20training%20energy/biology_mechanisms.md), [activation sparsity](../../research_notes/gametorch%20wins/activation_sparsity.md) and [schedule effects on energy to target](../../research_notes/Schedule%20bound%20energy%20to%20target/notes.md).
- The [original VGG efficiency notes](../../neuron-games/runs/vgg8b-h3-efficiency-20261227-0018/research.md) and [image selection review](EVIDENCE.md#record-26) record additional literature and hypotheses.
- Follow the diagnostics from [agreement](EVIDENCE.md#record-6) through [ordered draws](EVIDENCE.md#record-7), [competitive plasticity](EVIDENCE.md#record-8), [layer-wise evidence](EVIDENCE.md#record-18) and [the shared-credit derivation](EVIDENCE.md#record-1).

## Participation, sampling and gradient fidelity

| Source | Project discussion |
|---|---|
| [Katharopoulos & Fleuret · Not All Samples Are Created Equal](https://proceedings.mlr.press/v80/katharopoulos18a.html) | ResNet and H3, Adaptive rule, CNN analysis, Experiments |
| [Douc, Cappé & Moulines · Comparison of resampling schemes](https://arxiv.org/pdf/cs/0507025) | ResNet and H3 |
| [Balles et al., 2023 — A Negative Result on Gradient Matching for Selective Backprop](https://arxiv.org/abs/2312.05021) | ResNet and H3, Adaptive rule |
| [Tillé · Sampling theory slides](https://statistique.cuso.ch/fileadmin/statistique/YVES.TILLE.SLIDE.pdf) | ResNet and H3 |
| [Penn State STAT 506 · Unequal probability estimation](https://online.stat.psu.edu/stat506/Lesson03) | ResNet and H3 |
| [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162) | ResNet and H3 |
| [Efficient Backpropagation with Variance-Controlled Adaptive Sampling](https://arxiv.org/abs/2402.17227) | ResNet and H3, Adaptive rule |
| [Balles et al., Coupling Adaptive Batch Sizes with Learning Rates](https://proceedings.mlr.press/r15/balles17a.html) | ResNet and H3 |
| [Ordered SGD, AISTATS 2020](https://proceedings.mlr.press/v108/kawaguchi20a.html) | ResNet and H3 |
| [CAPSkip · Cancellation-Aware Prefix Skipping for Selective Backpropagation](https://arxiv.org/abs/2611.04611) | ResNet and H3, Adaptive rule |
| [Accelerating Minibatch Stochastic Gradient Descent using Stratified Sampling](https://arxiv.org/abs/1405.3080) | ResNet and H3 |
| [Determinantal Point Processes for Minibatch Diversification](https://proceedings.mlr.press/r15/zhang17a.html) | ResNet and H3 |
| [United Nations · Designing household survey samples](https://unstats.un.org/unsd/demographic/sources/surveys/Handbook23June05.pdf) | ResNet and H3 |
| [ATOMO · Communication-efficient learning via atomic sparsification](https://arxiv.org/abs/1806.04090) | ResNet and H3 |
| [Adaptive Sampling Strategies for Stochastic Optimization](https://arxiv.org/abs/1710.11258) | ResNet and H3 |
| [Accelerating Deep Learning by Focusing on the Biggest Losers](https://arxiv.org/abs/1910.00762) | ResNet and H3, Adaptive rule, CNN/SNN audit, CNN alternatives |
| [Accelerating CNN Training by Pruning Activation Gradients](https://arxiv.org/abs/1908.00173) | Adaptive rule |
| [InfoBatch: Lossless Training Speed Up by Unbiased Dynamic Data Pruning](https://arxiv.org/abs/2303.04947) | Adaptive rule |
| [An In-depth Study of Stochastic Backpropagation, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/890e018ca9c879c5ac01757239538f7c-Paper-Conference.pdf) | Adaptive rule, CNN/SNN audit |
| [E2-Train: Training State-of-the-art CNNs with Over 80% Energy Savings](https://arxiv.org/abs/1910.13349) | CNN/SNN audit |
| [Stochastic Backpropagation: A Memory Efficient Strategy for Training Video Models](https://arxiv.org/abs/2203.16755) | CNN/SNN audit |
| [A Resizable Mini-batch Gradient Descent based on a Multi-Armed Bandit](https://arxiv.org/abs/1711.06424) | CNN/SNN audit |
| [Adam with Bandit Sampling, NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/file/3a077e8acfc4a2b463c47f2125fdfac5-Paper.pdf) | CNN/SNN audit |
| [On the Convergence of SGD with Biased Gradients](https://arxiv.org/abs/2008.00051) | CNN alternatives |
| [SWAT, NeurIPS, §3.2](https://proceedings.neurips.cc/paper_files/paper/2020/file/b44182379bf9fae976e6ae5996e13cd8-Paper.pdf) | Experiments |

## Local updates, competition, games and feedback

| Source | Project discussion |
|---|---|
| [Akrout et al. · Deep Learning without Weight Transport](https://proceedings.neurips.cc/paper/2019/file/f387624df552cea2f369918c5e1e12bc-Paper.pdf) | ResNet and H3, Adaptive rule, CNN/SNN audit, CNN alternatives, Experiments, Energy strategy |
| [Nøkland & Eidnes · Training Neural Networks with Local Error Signals](https://proceedings.mlr.press/v97/nokland19a/nokland19a.pdf) | ResNet and H3, Adaptive rule, CNN/SNN audit, CNN alternatives |
| [Unsupervised Learning by Competing Hidden Units](https://arxiv.org/abs/1806.10181) | ResNet and H3 |
| [SoftHebb: Bayesian Inference in Unsupervised Hebbian Soft Winner-Take-All Networks](https://arxiv.org/abs/2107.05747) | ResNet and H3 |
| [Hebbian Deep Learning Without Feedback](https://arxiv.org/abs/2209.11883) | ResNet and H3, CNN alternatives |
| [Gerstner et al. · Eligibility traces and plasticity on behavioral time scales](https://www.frontiersin.org/journals/neural-circuits/articles/10.3389/fncir.2018.00053/full) | ResNet and H3, Adaptive rule |
| [Deep Learning With Asymmetric Connections and Hebbian Updates](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2019.00018/full) | ResNet and H3 |
| [Lin et al. · Proximal point algorithm for exclusive lasso models](https://arxiv.org/abs/1902.00151) | ResNet and H3 |
| [Cortical Prediction Markets](https://arxiv.org/abs/1401.1465) | Adaptive rule |
| [Jaderberg et al. · Decoupled neural interfaces using synthetic gradients](https://proceedings.mlr.press/v70/jaderberg17a.html) | Adaptive rule, CNN alternatives, Energy strategy |
| [Learning to Backpropagate via Coupled Direct Feedback Dynamics](https://arxiv.org/abs/2612.16729) | Adaptive rule |
| [Proximal Backpropagation](https://arxiv.org/abs/1706.04638) | Adaptive rule |
| [LocoProp](https://proceedings.mlr.press/v151/amid22a.html) | Adaptive rule |
| [Counterfactual Multi-Agent Policy Gradients](https://arxiv.org/abs/1705.08926) | Adaptive rule |
| [Kelly · Charging and rate control](https://www.statslab.cam.ac.uk/~fpk1/rate.html) | Adaptive rule |
| [FreezeOut: Accelerate Training by Progressively Freezing Layers](https://arxiv.org/abs/1706.04983) | Adaptive rule, Energy strategy |
| [Kernelized information bottleneck leads to biologically plausible 3-factor Hebbian learning in deep networks](https://arxiv.org/abs/2006.07123) | Adaptive rule |
| [LLS: Local Learning Rule for Deep Neural Networks Inspired by Neural Activity Synchronization](https://arxiv.org/pdf/2405.15868) | Adaptive rule |
| [Revisiting Locally Supervised Learning: an Alternative to End-to-end Training](https://arxiv.org/abs/2101.10832) | Adaptive rule |
| [Nonlinear Direct Feedback Alignment for Scalable Backpropagation-Free Training](https://arxiv.org/abs/2610.36718) | Adaptive rule |
| [Nøkland · Direct feedback alignment](https://proceedings.neurips.cc/paper_files/paper/2016/hash/d490d7b4576290fa60eb31b5fc917ad1-Abstract.html) | Adaptive rule, CNN alternatives |
| [Lillicrap et al., Random Synaptic Feedback Weights Support Error Backpropagation, 2016](https://www.nature.com/articles/ncomms13276) | Adaptive rule, Energy strategy |
| [NeuroFlux: Memory-Efficient CNN Training Using Adaptive Local Learning](https://arxiv.org/abs/2402.14139) | CNN/SNN audit |
| [Dendritic cortical microcircuits approximate the backpropagation algorithm](https://arxiv.org/abs/1810.11393) | CNN alternatives, Energy strategy |
| [Competitive Hebbian CNN training](https://iris.cnr.it/retrieve/b608fde5-c140-4684-b778-9cc2037d1080/prod_465267-doc_182672.pdf) | CNN alternatives |
| [Belilovsky et al., Decoupled Greedy Learning of CNNs](https://proceedings.mlr.press/v119/belilovsky20a.html) | CNN alternatives |
| [Scaling Forward Gradient With Local Losses](https://arxiv.org/abs/2210.03310) | CNN alternatives |
| [Principled Training of Neural Networks with Direct Feedback Alignment](https://arxiv.org/abs/1906.04554) | CNN alternatives |
| [Zihan et al., Can local learning match self-supervised backpropagation?](https://proceedings.mlr.press/v306/zihan26a.html) | CNN analysis |
| [Gong et al. · Cost of information in contextual bandits](https://proceedings.mlr.press/v306/gong26i.html) | Energy strategy |
| [Training Large Neural Networks With Low-Dimensional Error Feedback](https://arxiv.org/abs/2502.20580) | Energy strategy |

## CNN protocols, normalization and architectures

| Source | Project discussion |
|---|---|
| [Ioffe & Szegedy · Batch Normalization](https://proceedings.mlr.press/v37/ioffe15.pdf) | ResNet and H3 |
| [Yan et al. · Towards Stabilizing Batch Statistics in Backward Propagation of Batch Normalization](https://arxiv.org/abs/2001.06838) | ResNet and H3 |
| [Brock et al. · Adaptive gradient clipping](https://proceedings.mlr.press/v139/brock21a/brock21a.pdf) | ResNet and H3 |
| [DeVries & Taylor · Cutout](https://arxiv.org/pdf/1708.04552) | ResNet and H3 |
| [Cutout authors’ training implementation](https://github.com/uoguelph-mlrg/Cutout/blob/master/train.py) | ResNet and H3 |
| [ReSprop, CVPR 2020 — BP baseline](https://openaccess.thecvf.com/content_CVPR_2020/papers/Goli_ReSprop_Reuse_Sparsified_Backpropagation_CVPR_2020_paper.pdf) | ResNet and H3 |
| [Cutout authors’ ResNet implementation](https://github.com/uoguelph-mlrg/Cutout/blob/master/model/resnet.py) | ResNet and H3 |
| [Generalized Kullback-Leibler Divergence Loss](https://arxiv.org/pdf/2503.08038) | CNN alternatives |
| [RepDistiller implementation and benchmark](https://github.com/HobbitLong/RepDistiller) | CNN alternatives |
| [MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications](https://arxiv.org/abs/1704.04861) | CNN alternatives |
| [Network Decoupling: From Regular to Depthwise Separable Convolutions](https://arxiv.org/abs/1808.05517) | CNN alternatives |
| [Rethinking "Batch" in BatchNorm](https://arxiv.org/pdf/2105.07576) | Experiments |

## Spike learning, temporal data and benchmarks

| Source | Project discussion |
|---|---|
| [Bellec et al. · A solution to the learning dilemma for recurrent networks of spiking neurons](https://www.nature.com/articles/s41467-020-17236-y) | Adaptive rule, Energy strategy |
| [Synaptic Plasticity Dynamics for Deep Continuous Local Learning (DECOLLE)](https://arxiv.org/abs/1811.10766) | Adaptive rule |
| [Zenke Lab · Spiking Heidelberg Datasets](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/) | CNN/SNN audit |
| [Neuromorphic Sequential Arena · IJCAI 2025](https://www.ijcai.org/proceedings/2025/544) | CNN alternatives |
| [NeuroSeqBench implementation](https://github.com/liyc5929/neuroseqbench) | CNN alternatives |
| [Fra et al. · Neuromorphic activity recognition](https://iris.polito.it/retrieve/e384c434-9127-d4b2-e053-9f05fe0a1d67/Fra_2022_Neuromorph._Comput._Eng._2_014006.pdf) | CNN alternatives |
| [NeHAR implementation](https://github.com/neuromorphic-polito/NeHAR) | CNN alternatives |
| [NeurIPS 2025 – Multiplication-Free Parallelizable Spiking Neurons](https://proceedings.neurips.cc/paper_files/paper/2025/hash/5f40a99efedc1148a061d80201949c84-Abstract-Conference.html) | CNN alternatives |
| [ICLR 2025 – Temporal SNN experiments](https://openreview.net/pdf/775b4eb993bb0d63b6615b593db1d64bfd767874.pdf) | CNN alternatives |
| [NeurIPS 2024 – Spiking Transformer experiments](https://proceedings.neurips.cc/paper_files/paper/2024/file/137101016144540ed3191dc2b02f09a5-Paper-Conference.pdf) | CNN alternatives |
| [ICML 2025 – Efficient Logit-based Knowledge Distillation](https://proceedings.mlr.press/v267/yu25y.html) | CNN alternatives |
| [ICLR 2024 – Temporal processing experiments](https://proceedings.iclr.cc/paper_files/paper/2024/file/4df1cc5a7528b7197ad8ae76ff30107a-Paper-Conference.pdf) | CNN alternatives |
| [Spike encoding techniques for IoT time-varying signals benchmarked on a neuromorphic classification task — Frontiers in Neuroscience, 2022](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.999029/full) | CNN alternatives, SNN data |
| [Enhanced Hand-Oriented Activity Recognition Based on Smartwatch Sensor Data Using LSTMs (2020)](https://www.mdpi.com/2073-8994/12/9/1570) | CNN alternatives |
| [Bittar & Garner, 2022 — A surrogate gradient spiking baseline for speech command recognition](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/full) | CNN alternatives, SNN data |
| [Loss shaping enhances exact gradient learning with Eventprop in spiking neural networks](https://arxiv.org/abs/2212.01232) | CNN alternatives |
| [UCI WISDM smartphone and smartwatch dataset](https://archive-beta.ics.uci.edu/dataset/507/wisdm%2Bsmartphone%2Band%2Bsmartwatch%2Bactivity%2Band%2Bbiometrics%2Bdataset) | CNN alternatives |
| [A Study on the Influence of Sensors in Frequency and Time Domains on Context Recognition](https://www.mdpi.com/1424-8220/23/12/5756) | CNN alternatives |
| [DelRec · Learning delays in recurrent spiking neural networks](https://arxiv.org/html/2509.24852v3) | SNN data |
| [SHD recurrent baseline, Table I](https://www.kip.uni-heidelberg.de/Veroeffentlichungen/download.php/6616/temp/4143-3.pdf) | SNN data |
| [Zenke and Vogels, Table 1](https://research-explorer.ista.ac.at/download/8253/11131/2021_NeuralComputation_Zenke.pdf) | SNN data |
| [DECOLLE · Synaptic plasticity dynamics for deep continuous local learning](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00424/full) | Energy strategy |
| [ReckOn: A 28nm Sub-mm2 Task-Agnostic Spiking Recurrent Neural Network Processor Enabling On-Chip Learning over Second-Long Timescales](https://arxiv.org/abs/2208.09759) | Energy strategy |
| [NeuroBench](https://www.nature.com/articles/s41467-025-56739-4) | Energy strategy |

## Energy, memory, hardware and numerical methods

| Source | Project discussion |
|---|---|
| [Pollux: Co-adaptive Cluster Scheduling for Goodput-Optimized Deep Learning](https://arxiv.org/abs/2008.12260) | ResNet and H3 |
| [Zeus: Understanding and Optimizing GPU Energy Consumption of DNN Training](https://arxiv.org/abs/2208.06102) | ResNet and H3 |
| [Faster Neural Network Training with Approximate Tensor Operations — NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/file/eaa1da31f7991743d18dadcf5fd1336f-Paper.pdf) | Adaptive rule, Energy strategy |
| [PyTorch · torch.nonzero and synchronization](https://docs.pytorch.org/docs/stable/generated/torch.nonzero.html) | Adaptive rule |
| [Benchmarking Neural Network Training Algorithms](https://arxiv.org/abs/2306.07179) | Adaptive rule |
| [PyTorch CUDA BatchNorm implementation](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/Normalization.cuh) | Adaptive rule |
| [NVIDIA · Convolution performance guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/) | CNN alternatives |
| [NVIDIA · Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) | CNN alternatives |
| [Berger & Colella · Adaptive mesh refinement](https://zenodo.org/records/1253914) | CNN alternatives |
| [Harten](https://onlinelibrary.wiley.com/doi/abs/10.1002/cpa.3160481201) | CNN alternatives |
| [Micikevicius · 3D finite difference computation on GPUs](https://developer.download.nvidia.com/CUDA/CUDA_Zone/papers/gpu_3dfd_rev.pdf) | CNN alternatives |
| [Sweldens](https://www.sciencedirect.com/science/article/pii/S1063520396900159) | CNN alternatives |
| [Lavin & Gray](https://openaccess.thecvf.com/content_cvpr_2016/papers/Lavin_Fast_Algorithms_for_CVPR_2016_paper.pdf) | CNN alternatives |
| [SBNet · Sparse blocks network](https://openaccess.thecvf.com/content_cvpr_2018/CameraReady/1957.pdf) | CNN alternatives |
| [Dynamic Convolutions](https://openaccess.thecvf.com/content_CVPR_2020/papers/Verelst_Dynamic_Convolutions_Exploiting_Spatial_Sparsity_for_Faster_Inference_CVPR_2020_paper.pdf) | CNN alternatives |
| [DeltaCNN supplement](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Parger_DeltaCNN_End-to-End_CNN_CVPR_2022_supplemental.pdf) | CNN alternatives |
| [FlashAttention](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html) | CNN alternatives |
| [Yang et al., gradient filtering](https://openaccess.thecvf.com/content/CVPR2023/papers/Yang_Efficient_On-Device_Training_via_Gradient_Filtering_CVPR_2023_paper.pdf) | CNN alternatives, CNN analysis, Energy strategy |
| [ActNN · Reducing training memory footprint via 2-bit activation compressed training](https://proceedings.mlr.press/v139/chen21z) | Energy strategy |
| [Accelerated CNN Training Through Gradient Approximation](https://arxiv.org/abs/1908.05460) | Energy strategy |
| [On-Device Training Under 256KB Memory](https://arxiv.org/abs/2206.15472) | Energy strategy |
| [MLPerf Power: Benchmarking the Energy Efficiency of Machine Learning Systems from Microwatts to Megawatts for Sustainable AI](https://arxiv.org/abs/2410.12032) | Energy strategy |
| [No Train No Gain: Revisiting Efficient Training Algorithms For Transformer-based Language Models](https://arxiv.org/abs/2307.06440) | Energy strategy |

## Sensory coding and visual system analogies

| Source | Project discussion |
|---|---|
| [Hosoya et al., 2005 — Dynamic predictive coding by the retina](https://www.nature.com/articles/nature03689) | CNN alternatives |
| [Efficient Coding by Midget and Parasol Ganglion Cells in the Human Retina, 2020](https://pubmed.ncbi.nlm.nih.gov/32533915/) | CNN alternatives |
| [Ölveczky et al., 2003 — Segregation of object and background motion](https://www.nature.com/articles/nature01652) | CNN alternatives |
| [Soto et al., Visual properties of human retinal ganglion cells](https://pmc.ncbi.nlm.nih.gov/articles/PMC7886124/) | CNN alternatives |
| [Dacey & Petersen, human midget and parasol cells](https://pubmed.ncbi.nlm.nih.gov/1409680/) | CNN alternatives |
| [Muckli et al., Contextual Feedback to Superficial Layers of V1](https://pubmed.ncbi.nlm.nih.gov/26441356/) | CNN alternatives |
| [Nonlinear receptive fields evoke redundant retinal coding of natural scenes](https://www.nature.com/articles/s41586-024-08212-3) | CNN alternatives |
| [Srinivasan, Laughlin & Dubs, retinal predictive coding](https://pubmed.ncbi.nlm.nih.gov/6129637/) | CNN alternatives |
| [Kuffler, retinal receptive fields](https://journals.physiology.org/doi/10.1152/jn.1953.16.1.37) | CNN alternatives |
| [Pitkow & Meister](https://pmc.ncbi.nlm.nih.gov/articles/PMC3725273/) | CNN alternatives |
| [Smirnakis et al., 1997](https://pubmed.ncbi.nlm.nih.gov/9052781/) | CNN alternatives |
| [Baccus & Meister, 2002](https://www.cns.nyu.edu/csh/csh04/Articles/Baccus-Meister-02.pdf) | CNN alternatives |
| [Turner & Rieke, 2016](https://pubmed.ncbi.nlm.nih.gov/27263968/) | CNN alternatives |
| [Laughlin et al., The Metabolic Cost of Neural Information](https://www.princeton.edu/~wbialek/our_papers/laughlin%2Bal_98.pdf) | CNN alternatives |
| [Schwartz et al., 2012](https://www.nature.com/articles/nn.3225) | CNN alternatives |
| [Okawa et al., 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2615811/) | CNN alternatives |
| [Ganglion-cell information transmission](https://pubmed.ncbi.nlm.nih.gov/15341738/) | CNN alternatives |
| [Lichtsteiner et al., 2008](https://www.ifi.uzh.ch/dam/jcr%3A18928364-d16b-4403-9217-2098aaad72bd/lichtsteiner_dvs_jssc08.pdf) | CNN alternatives |
| [Ferster, Chung & Wheat, 1996](https://pubmed.ncbi.nlm.nih.gov/8637573/) | CNN alternatives |
| [Hubel & Wiesel, 1962](https://pubmed.ncbi.nlm.nih.gov/14449617/) | CNN alternatives |

## Other biological analogies and modulatory signals

| Source | Project discussion |
|---|---|
| [Energy-efficient synaptic plasticity](https://pmc.ncbi.nlm.nih.gov/articles/PMC7082127/) | Adaptive rule |
| [Cichon & Gan, 2015](https://pubmed.ncbi.nlm.nih.gov/25822789/) | Adaptive rule |
| [Branco et al., 2008](https://pubmed.ncbi.nlm.nih.gov/18701072/) | Adaptive rule |
| [Harris et al., 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4691239/) | Adaptive rule |
| [Longden et al., 2017](https://pubmed.ncbi.nlm.nih.gov/28319610/) | Adaptive rule |
| [Ohkubo et al., 2017](https://www.nature.com/articles/nplants201729) | Adaptive rule |
| [eLife · Article 92595](https://elifesciences.org/articles/92595) | Adaptive rule |
| [Kimpo et al.](https://pubmed.ncbi.nlm.nih.gov/24755290/) | Adaptive rule |
| [Eshel et al.](https://pubmed.ncbi.nlm.nih.gov/26322583/) | Adaptive rule |
| [He et al., 2015](https://pubmed.ncbi.nlm.nih.gov/26593091/) | Adaptive rule, CNN alternatives, CNN analysis, Energy strategy |
| [Oh et al., 2015](https://pubmed.ncbi.nlm.nih.gov/25558061/) | Adaptive rule |
| [Harvey and Svoboda, 2007](https://www.nature.com/articles/nature06416) | Adaptive rule |
| [Competition between recently potentiated synaptic inputs — Sajikumar et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4143050/) | Adaptive rule |
| [Schultz, Dayan and Montague — A Neural Substrate of Prediction and Reward](https://pubmed.ncbi.nlm.nih.gov/9054347/) | Adaptive rule |
| [Sejnowski · PubMed 925522](https://pubmed.ncbi.nlm.nih.gov/925522/) | CNN alternatives |
| [Reward-modulated plasticity](https://pmc.ncbi.nlm.nih.gov/articles/PMC6634722/) | CNN alternatives |
| [Three-factor plasticity](https://pmc.ncbi.nlm.nih.gov/articles/PMC4717313/) | CNN alternatives |
| [Fiete & Seung, perturbation-based gradient learning](https://pubmed.ncbi.nlm.nih.gov/16907616/) | CNN alternatives |
| [Yagishita et al., Science](https://pmc.ncbi.nlm.nih.gov/articles/PMC4225776/) | Experiments, Energy strategy |
| [Human dopamine recordings](https://pmc.ncbi.nlm.nih.gov/articles/PMC4711839/) | Experiments |
| [Francioni et al., Nature](https://pmc.ncbi.nlm.nih.gov/articles/PMC13112360/) | Experiments |
| [Nature · Cortical feedback, s41586-023-06007-6](https://www.nature.com/articles/s41586-023-06007-6) | Energy strategy |
| [Williams & Holtmaat](https://pubmed.ncbi.nlm.nih.gov/30472077/) | Energy strategy |
| [Doron et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7612443/) | Energy strategy |
| [Leinweber et al.](https://pubmed.ncbi.nlm.nih.gov/28910624/) | Energy strategy |
| [Attinger et al.](https://www.sciencedirect.com/science/article/pii/S0092867417305834) | Energy strategy |
| [Nature Neuroscience · s41593-021-00857-x](https://www.nature.com/articles/s41593-021-00857-x) | Energy strategy |
| [Behrens et al., 2007](https://doi.org/10.1038/NN1954) | Energy strategy |
| [Diffuse teaching signals in a spiking-network model](https://pubmed.ncbi.nlm.nih.gov/42735310/) | Energy strategy |
| [Compartment-specific plasticity](https://pubmed.ncbi.nlm.nih.gov/40245144/) | Energy strategy |
| [Cortical mismatch study](https://pubmed.ncbi.nlm.nih.gov/42818823/) | Energy strategy |
| [Jordan & Keller, 2020](https://pubmed.ncbi.nlm.nih.gov/33091338/) | Energy strategy |
| [Thomas et al., 2024](https://pubmed.ncbi.nlm.nih.gov/38697110/) | Energy strategy |
| [Hippocampal plasticity, 2026](https://www.nature.com/articles/s41467-026-71503-y) | Energy strategy |
| [Like-to-like feedback in mouse visual cortex](https://www.nature.com/articles/s41586-025-08840-3) | Energy strategy |
| [Huh et al., 2018](https://pubmed.ncbi.nlm.nih.gov/29276127/) | Energy strategy |
