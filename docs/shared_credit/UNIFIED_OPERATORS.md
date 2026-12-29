# What CNNs and SNNs share

[Handoff](../../NEURON_GAMES_HANDOFF.md) · [Models and data](DATASETS_AND_MODELS.md) · [Evidence](EVIDENCE.md) · [References](REFERENCES.md)

**One learning interface, five existing adapters.** The same engine can run the operators for three image models and two spiking models. Each adapter specifies topology. Each operator specifies forward behavior, local state, parameter drive and credit returned to the preceding operator. The generic shared-credit rule added here specializes the learning computation of convolutional operators. Applying it to temporal eligibility remains a separate research question.

## Follow the code

| Responsibility | Existing implementation | Shared-credit behavior |
|---|---|---|
| Describe a model | [Five adapters](../../ng_v1_frozen/models.py) compose sequences, residual branches and LIF units. | The caller supplies a trunk and a dense head. No architecture switch or layer count in the rule. |
| Execute learning | [NeuronGames, Batch](../../ng_v1_frozen/engine.py) manage saved state, feedback and optimizer displacement. | [SharedCredit](../../ng_continuous/shared_credit.py) inherits the engine, overrides the gradient pass and reuses its KP optimizer step. The inherited hook named `controller` points to the game itself and `observe` is inert. No allocation policy runs. Do not call the legacy default gradient path to reproduce H3. |
| Local operators | [Sequence, Residual, Affine, Normalize, Gate, MaxPool, Flatten, Mean, LIF](../../ng_v1_frozen/operators.py) implement `forward` and `learn`. | The trunk and head use private operator objects sharing the model’s actual layers. Only trunk Conv2d weight correlation and KP input transport use the packed representation. |
| Estimate work | [Feature × return score](../../ng_continuous/h2.py) and [full saved rows](../../ng_continuous/h2_shared.py) are reused. | The [generic module](../../ng_continuous/shared_credit.py) draws once per input batch. The classifier, saved state, normalization, residual sums and gates retain the full example axis. |

## Minimal use

Build a fresh operator description with the model’s existing adapter. Place the split immediately before the head’s flattening or spatial pooling operation, so returning head credit has the trunk feature shape. The split belongs to the adapter. For a structured head supply the two sequences explicitly.

```python
from ng_continuous.shared_credit import SharedCredit
from ng_v1_frozen.operators import Sequence

# model is in train mode. blocks = adapter(model) and cut is the first head index.
trunk = Sequence(*blocks.ops[:cut])
head = Sequence(*blocks.ops[cut:])
game = SharedCredit(model, trunk, head, seed=seed)
logits, selected = game.gradients(inputs, labels)  # computes drives, no optimizer step
```

For training, `game.step(optimizer, inputs, labels)` zeroes gradients, calls the gradient pass and updates KP pairs. Use it once per batch instead of calling both APIs. The archived optimizer uses ordinary momentum SGD, no Nesterov, no separate optimizer weight decay and the engine’s mirrored decay. This interface expects a dense supervised classification head, a batch-first feature tensor and a linear per-row convolutional feedback map. Unsupported operations need their own adapters and tests. The [synthetic check](../../scripts/check_shared_credit.py) requires PyTorch and exercises grouped convolutions, empty and full selections, the bias sum and a dense head.

## Where the computation differs

For image data, an affine operator correlates the incoming drive with saved input patches. The head uses all examples. Convolutional learning packs the selected rows and one normalized group row if any examples were omitted. After the KP convolution, the reverse map expands to the full batch. The same mask applies at each convolution, including projections and depthwise groups. Gates and normalization operate on the expanded estimate. An identity shortcut passes its own signal and a projection shortcut executes the corresponding operators. The residual sums both returns.

For sequences, [LIF](../../ng_v1_frozen/operators.py) stores filtered traces and surrogate slopes. For input $x_t$ its presynaptic trace evolves as $e_t=\lambda e_{t-1}+x_t$. With incoming credit $m_t$ and slope $\psi_t$, a local weight drive has the form $\sum_{i,t}(m_{it}\odot\psi_{it})e_{it}^{\top}$. Recurrent input uses another trace of preceding spikes. The recurrent adapter divides accumulated spikes by $\sqrt T$ and the feedforward adapter takes the temporal mean. Their reset rules and slopes differ. This is local temporal eligibility without a reverse pass through all recurrent state transitions. The engine supports KP, symmetric and applicable direct feedback. Some older temporal experiments used direct signals or surrogate BPTT.

An SNN extension must define the admission unit, preserve forward voltage and spike trajectories, identify the expensive trace correlations and account for temporal state. Mixing examples before nonlinear thresholding or resetting changes the dynamics. Verify full-row equivalence and compare with dense KP, direct feedback and matched BPTT before measuring energy. A silent, time-summed trace, a MAC and an event-driven synaptic operation are different quantities.

## Checks performed for the handoff

On an RTX 5080 a synthetic dense KP pass gave exactly the native forward logits and finite parameter drives in all five adapters. The counted learning sites and feedback pairs were 6/7 for VGG8B, 20/20 for ResNet-18, 52/52 for MobileNetV2, 1/1 for recurrent LIF and 3/3 for feedforward LIF. A separate test compared the extracted rule with the original pilot across the three CNN adapters, 10 and 100 outputs and batch sizes 32 and 8. All 12 comparisons matched logits, source indices, probabilities and sampler state. The maximum relative parameter-drive difference was below $1.1\times10^{-5}$. These were local, synthetic, single-batch checks without optimization. Only the architecture-neutral test fixture is included. See [measurement boundaries](EVIDENCE.md) for the trained results.
