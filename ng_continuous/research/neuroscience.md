# Plasticity and credit assignment in Neuron Games

## What the neuroscience suggests

**A signal’s magnitude, the opportunity to change a synapse, and the benefit of that change are distinct quantities.** The strongest biological analogy for NG is a local record of what could change, coupled to a later signal that determines whether the particular change mattered. Biology provides evidence for several such mechanisms in specific circuits. It supplies no universal minibatch fraction, resource price, phase boundary, or reason to assume every layer should compete on every step.

For this analysis, *synaptic eligibility* is the local information that permits a weight update. The *decision record* is a historical account of which feasible allocation the controller executed. The first can exist even when the second has no causal value. A controller’s scalar loss residual should not replace the Kolen–Pollack (KP) teaching vector.

This is a targeted synthesis of 20 primary studies and models. Labels distinguish experimental evidence from computational results. The NG implications are hypotheses. They are not claims that a brain implements the corresponding algorithm.

## 1. What can be retained, and for how long?

| Primary source | Evidence and limits | Implication for NG |
|---|---|---|
| [Yagishita et al., 2014](https://pubmed.ncbi.nlm.nih.gov/25258080/) | **Striatal spine experiment.** Dopamine enhanced structural change in a restricted interval following glutamatergic activity. The measured outcome was spine enlargement. | A delayed factor needs a measurable interval of influence. No conversion from biological seconds to optimizer steps follows. |
| [Shindou et al., 2019](https://pubmed.ncbi.nlm.nih.gov/29603470/) | **Mouse striatal physiology.** Delayed dopamine selectively strengthened previously active connections, with timing and cell-type dependence. | A compact record of the relevant preceding event can support later credit assignment. Generic recent activity is less specific. |
| [He et al., 2015](https://pubmed.ncbi.nlm.nih.gov/26593091/) | **Cortical physiology and model.** Potentiation and depression had distinct latent traces and modulator sensitivities. | An unsigned norm discards evidence that changes point in opposing directions. Preserve the sign of a proposed change when scoring it. |
| [Bittner et al., 2017](https://pubmed.ncbi.nlm.nih.gov/28883072/) | **Hippocampal physiology.** An instructive plateau could strengthen inputs active seconds before or after it. This mechanism concerns CA1 place-field learning. | Useful temporal credit can extend beyond immediate coincidence. On shuffled CIFAR, different batches do not form a behavioral trajectory. The transferable link is persistence of an optimizer intervention. |
| [Milstein et al., 2021](https://pubmed.ncbi.nlm.nih.gov/34882093/) | **CA1 experiments and model.** Existing synaptic strengths helped explain why similar instructive events produced different signs of change. | The same action may have opposite effects in different states. Predict the change in utility conditional on state, including current learning rate and update history. |

## 2. An error signal does not automatically cause useful learning

| Primary source | Evidence and limits | Implication for NG |
|---|---|---|
| [Steinberg et al., 2013](https://pubmed.ncbi.nlm.nih.gov/23708143/) | **Rat behavior and causal intervention.** A perturbation mimicking a reward prediction error altered later learned behavior. | The criterion is a change in a subsequent outcome attributable to the intervention. A large contemporary loss alone cannot establish it. |
| [Eshel et al., 2015](https://pubmed.ncbi.nlm.nih.gov/26322583/) | **Mouse midbrain recordings and interventions.** Local inhibitory circuitry contributed to subtracting expected reward from the received reward. | Build the expectation from pre-decision information. A moving average can remove a trend yet still leave substantial uncertainty about the value of two alternative actions. |
| [Kimpo et al., 2014](https://pubmed.ncbi.nlm.nih.gov/24755290/) | **Cerebellar motor learning.** Similarly strong climbing-fiber error signals had different efficacy across two reflex-learning conditions. Mimicking the signal induced learning in only one condition. | Test whether equal-magnitude KP signals predict different gains as the eligibility, optimizer state or feasible allocation changes. This directly challenges a power-only reward. |
| [Attinger et al., 2017](https://pubmed.ncbi.nlm.nih.gov/28602353/) | **Mouse visual circuit.** Experience shaped visuomotor mismatch responses, which involved transient release from somatostatin-cell inhibition. | A mismatch requires a learned reference. In NG, the natural reference is the update or outcome predicted under a cheaper allocation. No forward inhibitory gate is required. |
| [Greenstreet et al., 2025](https://pubmed.ncbi.nlm.nih.gov/40369067/) | **Mouse behavior, causal manipulations and model.** An action prediction error reinforced repeated associations. It could not by itself account for reward-guided behavior. | Separate the ability to predict or repeat an update from its ability to improve the task. Momentum agreement could reflect persistence of a bad direction. |

## 3. Where should instruction enter a hierarchy?

| Primary source | Evidence and limits | Implication for NG |
|---|---|---|
| [Guerguiev, Lillicrap and Richards, 2017](https://elifesciences.org/articles/22901) | **Computational model.** Segregated dendritic compartments allow feedback to inform local plasticity in multilayer learning. | Keep forward activity and feedback credit conceptually distinct. Directly importing the model’s learning phases would change the current training pipeline. |
| [Sacramento et al., 2018](https://proceedings.neurips.cc/paper_files/paper/2018/file/1dc3a89d0d440ba31729b0ba74b93a33-Paper.pdf) | **Computational model.** Inhibitory predictions and compartmental processing can reveal a residual carrying teaching information under specified circuit assumptions. | A local predictor must improve on a simple conditional baseline. A weak residual can indicate successful prediction or a missing signal. Distinguish these at the level of weight updates. |
| [Payeur et al., 2021](https://pubmed.ncbi.nlm.nih.gov/33986551/) | **Computational model.** Bursts can convey feedback that coordinates plasticity across levels of a hierarchy. | A sparse instructive channel can complement dense representation. Test sparsity of learning information independently from the fraction of examples retained. |
| [Critical period plasticity enables credit assignment, 2026 preprint](https://pubmed.ncbi.nlm.nih.gov/42427530/) | **Zebrafish experiments and theory, preliminary.** Developmental experience shaped output connectivity in a manner that could subsequently direct instruction to relevant cells. | An allocation structure acquired once might remain useful later. A transferable frozen policy would support that hypothesis. This study does not establish an epoch-15 transition in CNNs. |

## 4. When is competition or perturbation justified?

| Primary source | Evidence and limits | Implication for NG |
|---|---|---|
| [Frey and Morris, 1997](https://pubmed.ncbi.nlm.nih.gov/9020359/) | **Hippocampal physiology.** Findings supported a transient local tag permitting later stabilization by shared protein resources. | Distinguish retaining a candidate change from committing it. A compressed decision record can persist after short-lived activations are released. |
| [Sajikumar et al., 2014](https://pubmed.ncbi.nlm.nih.gov/25092326/) | **Hippocampal physiology.** Recently potentiated inputs competed for factors needed for enduring plasticity during a particular distribution phase. | Competition has a specific rationale when two valuable actions cannot both be funded. It should predict which allocation wins under scarcity. A fixed allocation can be adequate when rankings never change. |
| [Kirkwood et al., 1996](https://pubmed.ncbi.nlm.nih.gov/8632826/) | **Rat visual cortex.** Sensory history shifted the transition between conditions favoring potentiation and depression. | A history-dependent threshold is a candidate alternative to a calendar-based switch. It should predict a reversal in preferred actions that a static threshold misses. |
| [Fiete and Seung, 2006](https://pubmed.ncbi.nlm.nih.gov/16907616/) | **Theory.** A local record of conductance perturbations can be correlated with objective changes to estimate gradients in a specified spiking network. | Preserve the record of the physical intervention. Changing a budget request while execution stays identical supplies no information about the benefit of added work. |
| [Bouvier et al., 2018](https://elifesciences.org/articles/31599) | **Cerebellar theory and slice physiology.** A proposed scheme distinguishes perturbation and later error evaluation. Some plasticity predictions had experimental support. Whole-circuit optimization remains a hypothesis. | Separate exploration from evaluation and estimate uncertainty in the comparison. A channel recording which alternative was taken cannot also certify it worked. |
| [Lansdell and Kording, 2023](https://pubmed.ncbi.nlm.nih.gov/37014913/) | **Theory and simulations.** A spike discontinuity can provide local causal information under a threshold-based identification argument. | A causal comparison needs an intervention capable of changing output. A CNN’s rounded allocation alone does not satisfy the assumptions of a biological spike-threshold estimator. |

## One mechanism to investigate

Ask whether a **change in allocation has a predictable, state-dependent effect**. Start with two legal, measurably distinct allocations of similar cost. With nested prefixes, the action is the complete vector of row-count changes, including any compensation in neighboring layers. Before observing new examples, record the feasible alternatives, their realized costs, the action probability and the pre-action state. Omit identical alternatives from policy learning and retain them as a negative control. Do not infer that all variation in later loss came from an individual layer.

For a research diagnostic, fork the same frozen training state and apply the alternative allocations to identical data, with the same optimizer, BN buffers, KP feedback, augmentation and random state. Score the outcomes on subsequent fresh, paired training data. The extra evaluation is a research cost, separate from any eventual online controller. Check whether the preferred allocation changes across states by more than the uncertainty in this comparison. If that preference changes, test whether pre-action information predicts its sign on held-out training states. An online implementation should only use information already available within the learning rule.

**Stopping criterion.** If one allocation keeps winning, use that fixed profile. If the winning allocation changes unpredictably, investigate estimator noise or randomization. Only predictable, consequential changes in the winning allocation support paying for an adaptive controller. These possibilities are compatible with the biological evidence above.

