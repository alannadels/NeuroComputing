# Continuous Neuron Games • shared-credit H3

This change isolates the learning rule from model construction and training protocols. It uses the universal operator interface from the [research snapshot](https://github.com/alannadels/NeuroComputing/tree/ba535f88a78b2c8734bbbcf355952d16be7223cf) and omits the earlier participation controller. No dataset, model name, batch size, architecture adapter, number of layers or experiment schedule is required by the rule.

## How to use it

Supply the existing model and two operator sequences that share its layers. The trunk produces batch-first features. The dense classification head maps them to logits. Place a flattening or pooling operation in the head when the trunk should receive spatial credit. Each call to `game.step` executes one learning update. Use `game.gradients` by itself for a diagnostic without an optimizer step.

```python
from ng_continuous.shared_credit import SharedCredit

game = SharedCredit(model, trunk, head, seed=seed)
logits, selected = game.step(optimizer, inputs, labels)
```

[The operators](ng_continuous/operators.py) implement forward calculation, saved state, local parameter drives and credit transport. [The engine](ng_continuous/engine.py) handles supervised error and Kolen–Pollack feedback. For the reference optimizer use momentum SGD with no additional weight decay. Each mirrored pair receives the same displacement and multiplicative decay. The engine also supports dense symmetric feedback and applicable direct feedback. Convolutional and temporal LIF operators use this same interface. Temporal eligibility has its own dynamics. Shared-credit training has only been tested on a convolutional trunk.

## What the rule does

1. Compute the full numerical forward pass and dense classifier update. From trunk features $h_i$ and classifier return $m_i$ calculate $r_i=\lVert h_i\rVert_F\lVert m_i\rVert_F$. Form $p_i=\min(1,r_i/\tau)$ with $\tau=(n^{-1}\sum_i r_i^3)^{1/3}$. An all-zero batch has all-zero probabilities. This cubic mean is a project choice.
2. Draw a single uniform shift on the cumulative probabilities in ascending score order. The expected number of source messages is $\sum_i p_i$. Apply inverse inclusion weighting once at the boundary. Keep the full batch axis so normalization and residual paths can redistribute credit. There is no controller, fixed count, minimum or epoch switch.
3. At each trunk convolution, form a matrix $A$ with one basis row per selected example and one normalized indicator for the omitted group when present. For activations $X$ and current drive $D$, correlate $AX$ with $AD$ and expand the KP return with $A^\top$. This preserves the group mean separately at every channel and spatial site. The cost is one extra convolution row for a nonempty omitted group. Variation around its mean is discarded. The resulting update can be biased.

[The implementation](ng_continuous/shared_credit.py) uses the same draw across the trunk. It preserves the dense head and treats grouped convolutions through their operator parameters. Models with unsupported operations need adapters and numerical checks.

## Verify without training

From the repository root, use a Python environment with PyTorch.

```shell
python -B scripts/check_shared_credit.py
```

The [CPU test](scripts/check_shared_credit.py) checks systematic inclusion, inverse weighting, projection extremes, grouped correlations, KP returns, forward agreement and finite drives for convolutional and dense temporal operators. It uses synthetic tensors.

## Evidence and limits

One exploratory ResNet-18 CIFAR-10 pilot reached 94% trailing-three validation at 124.16 kJ versus BP at 145.50 kJ. Final test accuracy was 93.76% versus 93.49%. The pilot took 11.61% longer and used 14.08% more peak memory. Both scored fixed KP controls used less energy over 50 epochs and missed the validation target. They used compact credit. A matched fixed-count arm with shared credit is needed to isolate the value of adaptive participation. The 13-of-32 counts are ablations only.

These results predate this extraction. They give no evidence of a shared-credit SNN win or multi-seed superiority. No training programs, model definitions, datasets, weights or run archives are included.

## Research record

- [Full handoff and derivation](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/NEURON_GAMES_HANDOFF.md) and [earlier VGG8B work](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/NEURON_GAMES_VGG_HANDOFF.md)
- [Shared CNN and SNN operator structure](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/docs/shared_credit/UNIFIED_OPERATORS.md) and [architecture and dataset inventory](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/docs/shared_credit/DATASETS_AND_MODELS.md)
- [Experimental evidence, target costs and provenance](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/docs/shared_credit/EVIDENCE.md)
- [References for each claim](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/docs/shared_credit/REFERENCES.md), [project reading index](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/docs/shared_credit/READING_INDEX.md) and [core BibTeX](https://github.com/alannadels/NeuroComputing/blob/ba535f88a78b2c8734bbbcf355952d16be7223cf/docs/shared_credit/core.bib)

The links point to the research commit. Its original package uses a legacy observation hook that is inert for H3. This extraction removes the hook and keeps all rows available throughout the operator chain.
