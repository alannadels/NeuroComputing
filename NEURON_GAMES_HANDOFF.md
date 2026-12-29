# Continuous Neuron Games • shared-credit H3

This change isolates the learning rule from model construction and training protocols. It uses the universal operator interface from the [research snapshot](https://github.com/alannadels/NeuroComputing/tree/ba535f88a78b2c8734bbbcf355952d16be7223cf) and omits the earlier participation controller. No dataset, model name, batch size, architecture adapter, number of layers or experiment schedule is required by the rule.

## How to use it

Put a supported PyTorch CNN in training mode on its final device and construct the game once. Use a plain momentum SGD optimizer on the same model parameters, with no extra weight decay. The game computes the mean softmax cross-entropy learning signal from logits and integer labels.

```python
import torch
from ng_continuous.models import MobileNetV2, resnet18, vgg8b
from ng_continuous.shared_credit import SharedCredit

build = resnet18  # or vgg8b or MobileNetV2
model = build(num_classes=10).to(device).train()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
game = SharedCredit(model, seed=seed)
for inputs, labels in loader:
    logits, selected = game.step(optimizer, inputs.to(device), labels.to(device))
```

The optional [CIFAR models](ng_continuous/models.py) use PyTorch and torchvision. Each accepts 32 × 32 RGB images. Set `num_classes=100` for CIFAR-100. The same models work with ordinary PyTorch training. They contain no learning code, architecture adapters or device transfers. The example assumes `device`, `seed` and `loader` are defined.

The builders preserve the experiment layouts and checkpoint names. VGG8B is a flat sequential network. ResNet-18 uses a 3 × 3 stride-one stem without an initial max-pool. MobileNetV2 keeps 32 × 32 through the first 24-channel bottleneck and averages the feature maps before `fc`.

Each step performs one forward, local learning pass and optimizer update under `torch.no_grad()`. Use `game.gradients(inputs, labels)` alone to inspect the drives stored in `.grad`. Follow it with `game.advance(optimizer)` to apply that update once. Calling `step` after `gradients` would run the model and sample again.

## What runs automatically

[Discovery](ng_continuous/operators.py) uses [PyTorch FX](https://docs.pytorch.org/docs/stable/fx.html) once to identify operations and their dependencies. It builds the local operator sequences using the model's original layer objects. The training loop executes those sequences, retaining state needed for local learning. There is no per-step symbolic trace, autograd graph or call to `loss.backward()`.

The first linear layer anchors the classifier. Its preceding flatten and global spatial mean, when present, belong to the dense head. The same rule identifies the feature tensor before that head on all three CNNs tested. Addition joins independently evaluated paths and sends learning credit to each branch. The automatic path supports batch-first, single-input classification with standard Conv2d including groups, affine BatchNorm, ReLU and ReLU6, MaxPool2d, identity, spatial mean or adaptive average pooling to 1×1, flattening after the batch axis, linear layers and equal-shape additive residuals.

Use a static, traceable forward. Arbitrary functional layers, tied parameters, dynamic control flow, custom forward hooks and general branching are outside the supported contract. Check numerical agreement before adding a new model family. The explicit `SharedCredit(model, trunk, head, seed=seed)` API remains available. Spiking sequences still require explicit operators.

[The operators](ng_continuous/operators.py) implement forward calculation, saved state, local parameter drives and credit transport. [The engine](ng_continuous/engine.py) handles supervised error and Kolen–Pollack feedback. For the reference optimizer use momentum SGD with no additional weight decay. Each mirrored pair receives the same displacement and multiplicative decay. The engine also supports dense symmetric feedback and applicable direct feedback. Convolutional and temporal LIF operators use this same interface. Temporal eligibility has its own dynamics. Shared-credit training has only been tested on a convolutional trunk.

## What the rule does

1. Compute the full numerical forward pass and dense classifier update. From trunk features $h_i$ and classifier return $m_i$ calculate $r_i=\lVert h_i\rVert_F\lVert m_i\rVert_F$. Form $p_i=\min(1,r_i/\tau)$ with $\tau=(n^{-1}\sum_i r_i^3)^{1/3}$. An all-zero batch has all-zero probabilities. This cubic mean is a project choice.
2. Draw a single uniform shift on the cumulative probabilities in ascending score order. The expected number of source messages is $\sum_i p_i$. Apply inverse inclusion weighting once at the boundary. Keep the full batch axis so normalization and residual paths can redistribute credit. There is no controller, fixed count, minimum or epoch switch.
3. At each trunk convolution, form a matrix $A$ with one basis row per selected example and one normalized indicator for the omitted group when present. For activations $X$ and current drive $D$, correlate $AX$ with $AD$ and expand the KP return with $A^\top$. This preserves the group mean separately at every channel and spatial site. The cost is one extra convolution row for a nonempty omitted group. Variation around its mean is discarded. The resulting update can be biased.

[The implementation](ng_continuous/shared_credit.py) uses the same draw across the trunk. It preserves the dense head and treats grouped convolutions through their operator parameters. An unsupported operation requires a new local operator and numerical checks before automatic discovery can use it.

## Verify without training

From the repository root, use a Python environment with PyTorch.

```shell
python -B scripts/check_shared_credit.py
```

With torchvision installed, run `python -B scripts/check_shared_credit.py --models` to include all three CIFAR models with 10 and 100 outputs. This compares the discovered forward and BatchNorm buffers with native PyTorch, verifies forward MACs against the experiment records and checks a synthetic KP update. It requires no downloads or GPU.

The [CPU test](scripts/check_shared_credit.py) checks discovery, systematic inclusion, inverse weighting, projection extremes, grouped correlations, KP returns, forward agreement and finite drives for convolutional and dense temporal operators. It uses synthetic tensors. The grouped momentum update applies the same multiplicative decay and SGD displacement to each mirrored pair as the reference pilot.

## Evidence and limits

One exploratory ResNet-18 CIFAR-10 pilot reached 94% trailing-three validation at 124.16 kJ versus BP at 145.50 kJ. Final test accuracy was 93.76% versus 93.49%. The pilot took 11.61% longer and used 14.08% more peak memory. Both scored fixed KP controls used less energy over 50 epochs and missed the validation target. They used compact credit. A matched fixed-count arm with shared credit is needed to isolate the value of adaptive participation. The 13-of-32 counts are ablations only.

A repeat with automatic discovery on the same seed (301) reached the 94% rolling validation target at epoch 49 using 120.37 kJ. Over 50 epochs it used 122.66 kJ and scored 93.24% on the test set. The archived BP run scored 93.49%. Training energy excludes evaluation and checkpointing. These runs share one seed.

The discovery test reproduced logits, source draws and probabilities on 12 synthetic comparisons covering three CNNs, 10 and 100 output classes, and batches of 8 and 32. Relative parameter-drive differences stayed below 0.0001. These checks cannot establish a shared-credit SNN win or multi-seed superiority. Training programs, datasets, weights and run archives remain outside this extraction.

## Research record

- [Full handoff and derivation](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/NEURON_GAMES_HANDOFF.md) and [earlier VGG8B work](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/NEURON_GAMES_VGG_HANDOFF.md)
- [Shared CNN and SNN operator structure](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/docs/shared_credit/UNIFIED_OPERATORS.md) and [architecture and dataset inventory](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/docs/shared_credit/DATASETS_AND_MODELS.md)
- [Experimental evidence, target costs and provenance](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/docs/shared_credit/EVIDENCE.md)
- [References for each claim](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/docs/shared_credit/REFERENCES.md), [project reading index](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/docs/shared_credit/READING_INDEX.md) and [core BibTeX](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/docs/shared_credit/core.bib)

The links point to the research commit. Its original package uses a legacy observation hook that is inert for H3. This extraction removes the hook and keeps all rows available throughout the operator chain.
