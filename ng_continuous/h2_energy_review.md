# When should a KP teaching signal travel?

## Decision

Make one decision while the classifier is still cheap, before any convolutional credit is computed. Keep the original forward function, full classifier, KP feedback and universal operators. When an example is admitted, reuse that decision for all six convolutional layers. The decisive change is the amount of the backward pass one decision controls.

The prototype uses a normalized lottery for computational work. The teaching signal determines admission and carries signed credit. We have evidence for sampling quality and computational savings at particular model states. We do not yet have evidence for a KP-specific efficiency advantage over backpropagation with the same mechanism.

This is a targeted literature review across systems, machine learning, neuroscience, physiology and resource allocation. The biological examples motivate experimental choices. None validates GPU energy use or implies that a biological circuit uses inverse-probability weighting.

## 1. The mechanism and the cost it can avoid

For an example \(j\), let \(h_j\) be the features entering the classifier and \(m_j\) the signed teaching signal returning from it by KP. Take their norms only for admission. Retain the signs in the update.

\[
s_j=\|h_j\|_2\|m_j\|_2,\quad
T^2=\frac{1}{B}\sum_j s_j^2,\quad
p_j=\min(1,s_j/T).
\]

Use a single Bernoulli draw \(z_j\) per example. For admitted rows apply \(m_j/p_j\) once at the boundary. Keep this set for transport and plasticity. Scores of zero are skipped. If all scores vanish the convolutional path does no work. The classifier still learns. One draw set avoids repeated multiplication of inverse probabilities. The actual implementation gathers each saved tensor using the same indices as it is consumed. It still stores full-batch activations. See [the prototype](h2_shared.py).

There is no count to choose. Equal positive scores imply a dense step. If only a few scores are appreciable, those examples carry most of the expected computation. Multiplying every score by the same positive factor changes no probabilities. **The rule measures concentration, not absolute progress or convergence.** It need not increase or decrease monotonically with batch size, learning rate or epoch. It cannot promise a reduction when all work is equally important.

### A precise interpretation of the game

Consider the following normalized local surrogate for a fixed full batch with at least one positive score. For positive scores choose \(0<p_j\le 1\) to minimize

\[
\mathcal L(p)=
\frac{\sum_j (1/p_j-1)s_j^2}{\sum_j s_j^2}
+\frac{1}{B}\sum_j p_j.
\]

The first term models sampling noise and the second the expected fraction of active paths. Differentiation gives exactly the probability above. This is a mathematical interpretation of a design choice. Equal weight for these two fractions is an implicit tradeoff even though there is no external budget or learned controller. An example with a large score increases the threshold faced by the other examples. Once the scores are fixed, the optimization is separable. Calling that interaction a strategic equilibrium would overstate the current implementation.

There is also a bound in the **score space**. Each term from a subthreshold example is \(s_j(T-s_j)\le T^2/4\). Hence total extra proxy variance is at most one quarter of the sum of squared scores. This bound holds for independent draws with contributions of norm \(s_j\). It does not bound relative error against the squared norm of the summed update, where cancellation matters. Here these are feature and returning feedback vectors. Their product is a proxy for the convolutional gradients.

### A deliberately stronger game hypothesis

A future, untested version could replace the linear fraction by a measured, normalized energy curve, without introducing a target count. Let \(C(k)\) be the energy of the common path at k active examples for a given device and shape. Define \(w_j=s_j^2/\sum_i s_i^2\), \(K=\sum_i z_i\), and let \(\bar C(k)=(C(k)-C(0))/(C(B)-C(0))\) for a positive endpoint difference. Use the potential

\[
\Phi(p)=\sum_j w_j(1/p_j-1)+\mathbb E[\bar C(K)].
\]

Give each path the cost of its own sampling loss plus its expected marginal contribution to energy,
\(w_j(1/p_j-1)+p_j\mathbb E[\bar C(K_{-j}+1)-\bar C(K_{-j})]\).
At fixed scores and independent draws, unilateral changes in this cost exactly match changes in the potential. Where the expected marginal energy \(d_j\) is positive the best response is \(\min(1,\sqrt{w_j/d_j})\). For nonpositive \(d_j\) a positive-score path prefers full inclusion. With a linear curve this recovers the tested rule. Nonlinear costs create dependence on the other participants' actions. These players are candidate example paths, not individual neurons. A neuronal game would additionally need to establish which populations act, how they benefit and what is learned.

**Do not put a solver or power monitor into every training step yet.** The candidate is already close to the cost of choosing the same path lengths for free at the mature checkpoint. A measured cost curve is hardware-dependent, the two-state audit does not identify it, and extra synchronization can erase gains. Keep it as a falsifiable next model only if the simple shared decision misses the energy target. [Kelly, Maulloo & Tan](https://www.statslab.cam.ac.uk/~fpk1/rate.html) connect local choices to shared network prices. [Paccagnan, Chandan & Marden](https://arxiv.org/abs/1807.01333) analyze how local utilities affect welfare in allocation games. [Balduzzi](https://arxiv.org/abs/1401.1465) makes neuronal incentives explicit via scoring rules. None of these papers establishes the proposed KP objective.

## 2. Neuroscience and energy allocation

| Evidence | Implication for the experiment |
| --- | --- |
| [Branco et al., Neuron 2008](https://pubmed.ncbi.nlm.nih.gov/18701072/) found local dendritic activity regulates presynaptic release probabilities, with related probabilities among nearby contacts. [Olsen, Bhandawat & Wilson, Neuron 2010](https://www.sciencedirect.com/science/article/pii/S0896627310002497) documented divisive normalization in fly olfaction. | A population reference is plausible. Shared probabilities do not imply that all contacts make the same random draw. Neither result selects RMS over other normalizations. |
| [Cichon & Gan, Nature 2015](https://pubmed.ncbi.nlm.nih.gov/25822789/) observed branch-specific calcium events potentiating coactive spines in mouse motor cortex. [Rowan et al., Neuron 2018](https://pubmed.ncbi.nlm.nih.gov/30122378/) showed inhibition modulated the effects of an instructive input on learning. | One shared event can coordinate many eligible sites. Preserve the signed teaching signal after deciding whether it travels. |
| [Tong et al., Cell Reports 2021](https://pubmed.ncbi.nlm.nih.gov/33503435/) report spatial interactions between neighboring synapses. [Rangaraju et al., Cell 2014](https://pubmed.ncbi.nlm.nih.gov/24529383/) measured local ATP production in response to activity. | Local interactions and actual resource consumption are separate observables. Measure other paths' responses to a larger bid, and measure energy independently. |
| [Harris et al., Current Biology 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4691239/) found that larger currents could convey more information, while information per estimated energy was highest near the measured operating point. [Howarth, Gleeson & Attwell](https://journals.sagepub.com/doi/full/10.1038/jcbfm.2012.35) decomposed neural signaling costs. | Track joules to matched accuracy and distinguish transport from plasticity. An ATP estimate and an RTX energy counter measure different things. |
| [Levy & Baxter](https://pubmed.ncbi.nlm.nih.gov/12040082/) modeled stochastic synaptic failures. [Presynaptic stochasticity and energy efficiency](https://pubmed.ncbi.nlm.nih.gov/34661525/) and [energy-efficient synapses and Bayesian inference](https://elifesciences.org/articles/92595) study stochastic transmission and reliability costs computationally. | Reliability can vary with usefulness. These models often assign explicit costs or change forward transmission. Our forward path is fixed. |
| [Guerguiev et al.](https://elifesciences.org/articles/22901), [Payeur et al.](https://www.nature.com/articles/s41593-021-00857-x) and [Bellec et al.](https://www.nature.com/articles/s41467-020-17236-y) study segregated signals, bursts and eligibility traces in models of credit assignment. | Separating eligibility from a teaching event is plausible. A future SNN version needs temporal accounting and an independent test of when states can be dropped. No SNN conclusion follows from this CNN audit. |

## 3. Broader biology and the limits of the analogy

* **Recruit upstream supply once.** [Longden et al.](https://pubmed.ncbi.nlm.nih.gov/28319610/) showed how a capillary signal can recruit upstream blood flow in mice. [Pries et al.](https://pubmed.ncbi.nlm.nih.gov/9683420/) modeled how upstream communication of metabolic demand affects stable distribution across a vascular network. This suggests testing a downstream decision with effects along the full supplying path.
* **Demand and the ability to respond are different.** [Tabata et al.](https://pubmed.ncbi.nlm.nih.gov/25324386/) and [Ohkubo et al.](https://www.nature.com/articles/nplants201729) studied nitrogen-demand signaling between plant roots and shoots. Systemic signals and local nutrient availability jointly matter. This motivates separately testing teaching magnitude, features, and their product. It does not identify a particular formula.
* **Flow is an incomplete proxy for value.** In *Physarum*, [Alim et al.](https://pubmed.ncbi.nlm.nih.gov/28465441/) studied signals traveling with flow, [Kramar & Alim](https://pubmed.ncbi.nlm.nih.gov/33619174/) found prior resource locations encoded in tube diameters, and [Marbach et al.](https://pubmed.ncbi.nlm.nih.gov/36916885/) found that vein fate depended on network context and delayed effects. Stale bid prediction could help memory, but it needs a same-count comparison with current scores, especially under changing augmentations.
* **Competition requires consequences.** [Kiers et al.](https://pubmed.ncbi.nlm.nih.gov/21836016/) studied reciprocal resource exchange in plant–fungus symbiosis. [Whiteside et al.](https://pubmed.ncbi.nlm.nih.gov/31178314/) examined fungal responses to uneven resource distribution. A score based solely on current magnitude does not yet establish reciprocal reward or strategic competition.

## 4. AI, statistics and GPU systems

| Closest work | Consequence for the Neuron Games claim |
| --- | --- |
| [Akrout et al., NeurIPS 2019](https://arxiv.org/abs/1904.05391) study modified Kolen–Pollack alignment and a weight mirror. | KP addresses how feedback matrices are learned. It does not by itself make dense reverse convolution cheaper. With equal decay and mirrored displacements the mismatch contracts as \((1-d)^t\). At 70,350 updates and \(d=10^{-4}\) only about 0.088% of the initial absolute discrepancy remains in exact arithmetic. Similar late symmetric results are plausible. |
| [Katharopoulos & Fleuret, ICML 2018](https://proceedings.mlr.press/v80/katharopoulos18a.html), [Jiang et al., Selective-Backprop](https://arxiv.org/abs/1910.00762), [Qin et al., InfoBatch](https://arxiv.org/abs/2303.04947) and [robust approximate importance sampling](https://papers.neurips.cc/paper/7957-training-deep-models-faster-with-robust-approximate-importance-sampling.pdf) address scoring, skipping and reweighting examples. | A selective learning pass and a cheap proxy for informative examples have clear precedents. Compare with output-error selection and a uniform baseline at equal cost. |
| [Goodfellow, 2015](https://arxiv.org/abs/1510.01799) and [per-example gradients for CNNs](https://arxiv.org/abs/1912.06015) motivate careful accounting for gradient norms. | The score used here is a boundary proxy. A convolution sums many overlapping patch contributions and permits cancellation. Directly computing every individual gradient just to select a subset can negate savings. |
| [Wangni et al., NeurIPS 2018](https://arxiv.org/abs/1710.09854), [ATOMO](https://arxiv.org/abs/1806.04090) and [Ye et al., ECCV 2020](https://arxiv.org/pdf/1908.00173) cover stochastic sparsification, importance weighting and pruning activation gradients. | Magnitude-based admission and compensation are familiar. The present unit of work is a complete example path in a KP network, and the scale sets itself from the current batch. |
| [Wang, Chen & Zhu, VCAS](https://arxiv.org/abs/2402.17227) sample activation gradients and weight computations and adapt sampling to control variance. | This is close prior art on joint savings. Our single decision is cheaper to execute than an equivalent series of independent decisions may be, but it creates correlated errors through BatchNorm. A direct comparison is needed. |
| [Balles et al., 2023](https://arxiv.org/abs/2312.05021) found limited gains over random selection despite matching last-layer gradient information. [Choi, CAPSkip, 2026 preprint](https://arxiv.org/abs/2611.04611) uses a cancellation criterion and a distortion budget for a compact selected-row backward pass with activation reuse. | The selection architecture alone is a weak novelty claim. CAPSkip's final-layer guarantee is narrower than global gradient accuracy. Its reported [normalization choices](https://arxiv.org/pdf/2611.04611) avoid the cross-example coupling that matters here. |
| [Ioffe & Szegedy, ICML 2015](https://proceedings.mlr.press/v37/ioffe15.pdf) give the minibatch normalization equations. | A shared mask across a mixing operator can bias transported signals even before accounting for altered reduction denominators. The treatment below is a diagnostic, not a proof of unbiased CNN gradients. |
| [Zeus, NSDI 2023](https://www.usenix.org/conference/nsdi23/presentation/you), [FlashAttention, NeurIPS 2022](https://papers.nips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html) and the [PyTorch nonzero documentation](https://docs.pytorch.org/docs/stable/generated/torch.nonzero.html) highlight energy, memory traffic, and synchronization. | Measure board joules. PyTorch's CUDA nonzero synchronizes the device and host. H2 invokes it eight times per step. The proposed rule invokes it once. The replay comparison removes several costs together and cannot isolate the cost of synchronization alone. |
| [ActNN, ICML 2021](https://proceedings.mlr.press/v139/chen21z.html) explores activation compression. | The current gate comes after the numerical forward, so full eligibility storage remains a separate problem. Any general compression lever must be offered to BP too. |

## 5. What would falsify the hypothesis?

Let \(J\) be an idealized fixed BatchNorm reverse operator with cross-example terms. Even with independent example draws and positive probabilities, reusing the same mask at the output and input gives

\[
\mathbb E\left[z_i\sum_j J_{ij}z_j m_j/p_j\right]
=J_{ii}m_i+p_i\sum_{j\ne i}J_{ij}m_j.
\]

The actual retained-row operator additionally changes the reduction population. Consequently the signed message is corrected at admission where it has positive support, yet end-to-end unbiasedness does not follow. Empirical layer-by-layer drift, tiny support events and training stability are essential measurements.

1. Test the common-path KP variant from scratch before spending on a sweep. Keep the original data split, learning-rate schedule, precision and forward computation. Report joules through a common rolling validation target and final accuracy. A method missing that target is a miss.
2. Compare symmetric transport with the same decision and a trainable BP control with identical eligibility access. Include reduced-batch BP, full KP, fixed KP, output-error ranking and a shuffled control at matching counts. Pair seeds and measure peak allocation. A generic improvement to both feedback methods supports a sampling contribution.
3. If performance is promising but memory fails, test a causal previous-visit score for preordering while keeping the classifier dense. Explicitly account for cold-start memory, stale scores, permutations and storage. A cheap upper bound based on replayed counts is not a deployable policy.
4. Consider a measured energy potential only after identifying a nonlinear cost large enough to justify its own overhead. The strongest claim requires an advantage attributable to the interaction itself, beyond ordinary selective learning.

