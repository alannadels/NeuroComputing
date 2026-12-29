# Architecture and dataset inventory

[Handoff](../../NEURON_GAMES_HANDOFF.md) · [Shared operators](UNIFIED_OPERATORS.md) · [Research evidence](EVIDENCE.md) · [Sources by claim](REFERENCES.md)

The project contains several generations of learning code. **An adapter, a short screen, an older training experiment and a trained shared-credit result are different levels of evidence.** The convolutional data package and the historical spiking package both use the Python name `neuron_games`. Choose the import root deliberately.

## Convolutional experiments

Both [CIFAR datasets](https://www.cs.toronto.edu/~kriz/cifar.html) have RGB 32 × 32 inputs. [The project loader](../../neuron-games/cifar/neuron_games/data.py) holds out 5,000 of the 50,000 training items using a seeded permutation. The remaining 45,000 train the model. Keep all 10,000 official test images sealed until the final evaluation. The recorded augmentation normalizes per channel, then applies a random padded crop and horizontal flip during training. The 32-example study re-batches the sampler and includes the tail of eight. Its protocol differs from simply iterating the loader defaults.

| Family | Implementation and primary reference | CIFAR-10 evidence | CIFAR-100 evidence |
|---|---|---|---|
| VGG8B | [Builder](../../neuron-games/cifar/neuron_games/model.py) following [Nøkland & Eidnes, ICML 2019](https://proceedings.mlr.press/v97/nokland19a.html). Six 3×3 convolutions, four max-pools, a 1,024-unit hidden classifier and output. No dropout in the local model. | [Adaptive H3 and scored fixed KP](../../NEURON_GAMES_VGG_HANDOFF.md), candidate runs and short transfer screen. | Earlier CNN comparisons and short transfer screen. |
| ResNet-18 | [Builder](../../resnet18/local.py) based on [He et al.](https://arxiv.org/abs/1512.03385). CIFAR stem has a 3×3 stride-one convolution and no initial max-pool. Residual blocks include learned projections. | Short screen, 3-seed compact study and **one shared-credit pilot** with 10 outputs. | Short transfer screen. |
| MobileNetV2 | [Builder](../../resnet18/mobile.py) based on [Sandler et al.](https://arxiv.org/abs/1801.04381). Adapted CIFAR strides, depthwise groups, linear bottlenecks and optional skips. | Short transfer screen and earlier local experiments. | Short transfer screen. |

[The short transfer screen](EVIDENCE.md) used 256 updates per run across six model–dataset combinations, seven methods and three seeds. It measured opening behavior. No test accuracy or energy to a final quality target follows from that screen. All six combinations passed synthetic forward and drive checks for the extracted rule. Training with shared credit has only been measured for the one CIFAR-10 ResNet-18 pilot.

Published recipes must be matched before comparing target costs. For example, [Cutout](https://arxiv.org/abs/1708.04552), its [ResNet definition](https://github.com/uoguelph-mlrg/Cutout/blob/master/model/resnet.py) and [training script](https://github.com/uoguelph-mlrg/Cutout/blob/master/train.py) give a separate CIFAR reference. Audit width, augmentation, schedules, data split, regularization, horizon, test versus validation and checkpoint choice. The pilot’s rolling 94% validation criterion is a project decision. It cannot be read directly from an external test-accuracy table.

## Temporal and event data

| Data and source | Local model and protocol | Evidence boundary |
|---|---|---|
| [Spiking Heidelberg Digits (SHD)](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/) | [RecurrentLIF](../../recurrent-lif/train.py), 700 inputs, 128 hidden units by default, 20 outputs. [Loader](../../recurrent-lif/data.py) bins the first second into 100 time steps with binary occupancy. Fix 800 validation items from the official training split and retain the official test split. | [Older paired audit](../../reports/paired-audit.md) compared BPTT and three-factor learning. The existing recurrent adapter passed a dense synthetic KP check. |
| [WISDM smartphone and smartwatch](https://archive.ics.uci.edu/dataset/507/wisdm%2Bsmartphone%2Band%2Bsmartwatch%2Bactivity%2Band%2Bbiometrics%2Bdataset) | [LocalFF](../../recurrent-lif/compare_snn.py) over [feedforward LIF](../../recurrent-lif/wisdm_ff.py), watch gyroscope 3 → 128 → 256 → 256 → 18. [Loader](../../recurrent-lif/data.py) creates 200-sample windows with stride 100. For generalization, split by subject and normalize from training subjects. | The [older audit](../../reports/paired-audit.md) warns that shuffled overlapping windows and global normalization contaminate validation. Keep that protocol separate. The feedforward adapter passed a dense synthetic KP check. |
| [Spiking Speech Commands (SSC)](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/) | [Official-file fetcher](../../recurrent-lif/fetch_ssc.py) and [AudioLIF screen](../../recurrent-lif/audio_pilot.py) group 700 event inputs into 70 channels over 100 steps. This differs from the [raw speech corpus](https://arxiv.org/abs/1804.03209). | [Validation pilot](../../reports/SSC-pilot.jsonl). Keep the official test set separate. This is a separate audio model. |

No shared-credit SNN accuracy, training energy or convergence result has been established. The existing [CNN/SNN operator map](UNIFIED_OPERATORS.md) explains the shared abstractions. The [spiking CIFAR review](../../reports/SNN%20CIFAR%20accuracy%20without%20backprop.md) and [architecture notes](../../research_notes/SNN%20CIFAR%20accuracy%20without%20backprop/architecture.md) are design background for convolutional spiking models.

## Earlier image-to-spike experiments

The [five-dataset experiments](../../neuron-games/docs/EXPERIMENT_SUMMARY.md) include [MNIST](https://docs.pytorch.org/vision/master/generated/torchvision.datasets.MNIST.html), [Fashion-MNIST](https://arxiv.org/abs/1708.07747), [CIFAR-10 and CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) and [Tiny ImageNet](https://cs231n.stanford.edu/reports/2017/pdfs/935.pdf). Follow the [historical loader](../../neuron-games/src/neuron_games/data.py), [encoding](../../neuron-games/src/neuron_games/encoding.py), [spiking model](../../neuron-games/src/neuron_games/model.py), [learning rule](../../neuron-games/src/neuron_games/learning_rule.py) and [surrogate baseline](../../snn-surrogate-baseline). These experiments use earlier rate-coded LIF and three-factor formulations. Their outcomes cannot stand in for current CNN results or a new H3 SNN study.

## Next tests

First isolate adaptive participation by applying the same projection to the fixed-count controls. Then freeze the rule for transfer across the six image tasks. Cost accounting should follow actual operator shapes and batch sizes. For temporal transfer, start with the recurrent and feedforward adapters above. Compare state, logits and local returns at the dense limit before training. Report wall time, measured GPU energy, peak training allocation, estimated MACs and any spike-operation counts separately.
