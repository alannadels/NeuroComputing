# Can KP save energy by making one participation decision?

A frozen-state pilot on the RTX 5080. It measures energy per step and error against dense KP. No new end-to-end model was trained. The saved H2 model was used for the final state, so these are conditional measurements.

## GPU energy and runtime

| Method | Initial J/step | Initial ms | H2 checkpoint J/step | H2 checkpoint ms |
| --- | --- | --- | --- | --- |
| Full KP | 1.6234 | 6.029 | 1.6065 | 5.9 |
| H2 | 1.8223 | 8.207 | 1.6136 | 7.343 |
| H2 count replay, dense transport | 1.6403 | 5.868 | 1.4062 | 5.081 |
| Shared path | 1.6102 | 6.145 | 1.187 | 4.831 |
| Shared count replay | 1.6086 | 5.808 | 1.1766 | 4.442 |
| Fixed KP schedule replay | 1.1538 | 4.484 | 1.1713 | 4.367 |

The candidate sent 29.11 of 32 examples through the convolutional learning path at initialization and 13.63 at the H2 checkpoint in the timing windows. A single admission decision is used for the weight gradients and feedback products. All examples still contribute to the forward and classifier. Actual implementation gathers saved tensors on demand. It does not remove full-batch storage.

Each reported value averages two order-reversed windows of 384 minibatches after 128 warmup steps. The same 64 pre-augmented CIFAR-10 training batches were cycled. The NVML cumulative GPU energy counter was differenced with synchronization at both ends. Training-mode operators, momentum and KP kernels were executed with zero learning rate and zero decay. Model weights were checked for equality after timing. BatchNorm running statistics can change but training uses minibatch statistics. Final feedback was reconstructed approximately using the known decay and initial mismatch.

H2 uses dynamic masks and its normal internal bookkeeping, without the training runner’s additional epoch telemetry. The prefix controls reuse exact counts but take contiguous rows without the dynamic decisions or inverse weights. Fixed uses 512 sampled full-length batches from the prior schedule. These controls diagnose cost and do not represent equivalent updates. Energy cannot be compared directly with historical 50-epoch sampled-power totals. Only two timing windows were measured. Small differences are unresolved.

## Fidelity to full KP

Normalized error is the sum of squared weight-gradient differences across 64 batches divided by the summed squared dense target norm per convolution, then averaged equally across six convolutions. Lower is better. Uniform takes the first k shuffled examples with the same realized count. Every comparison used the same logits. Forced full admission matched dense KP gradients at both states.

| State | Method | Normalized error | Mean cosine | Largest norm ratio |
| --- | --- | --- | --- | --- |
| initial | shared | 0.0737 | 0.9647 | 1.118 |
| initial | uniform | 0.1155 | 0.9469 | 1.176 |
| initial | H2 | 0.1286 | 0.9411 | 1.13 |
| final | shared | 0.1437 | 0.9284 | 1.538 |
| final | uniform | 1.4908 | 0.5747 | 3.765 |
| final | H2 | 0.4754 | 0.8448 | 2.175 |

## What matters in the decision?

Each method assigns the same sorted probabilities to different examples. The same random draws per rank fix the count and inverse weights for each comparison. Three draws per batch, 64 batches. The interval is a paired percentile bootstrap over batches with 3,000 resamples. It describes diagnostic uncertainty for this model, not variation across training seeds. Symmetric uses the current forward weights for the reverse maps. It is a frozen check of the same mechanism relative to its own dense reference, not an accuracy or energy comparison of trained BP models.

| State | Ranking | Normalized error | 95% interval for error minus product |
| --- | --- | --- | --- |
| initial_kp | product | 0.0782 | reference |
| initial_kp | credit | 0.10997 | 0.02781 to 0.03605 |
| initial_kp | features | 0.07994 | 0.00084 to 0.00262 |
| initial_kp | error | 0.12298 | 0.04021 to 0.04962 |
| initial_kp | shuffle | 0.13062 | 0.04748 to 0.05773 |
| initial_symmetric | product | 0.07669 | reference |
| initial_symmetric | credit | 0.10999 | 0.02915 to 0.03749 |
| initial_symmetric | features | 0.07808 | 0.00055 to 0.00217 |
| initial_symmetric | error | 0.11789 | 0.03687 to 0.04567 |
| initial_symmetric | shuffle | 0.12613 | 0.04470 to 0.05438 |
| final_kp | product | 0.13908 | reference |
| final_kp | credit | 0.14316 | 0.00074 to 0.00798 |
| final_kp | features | 3.95032 | 2.59609 to 5.81200 |
| final_kp | error | 0.15231 | 0.00812 to 0.01878 |
| final_kp | shuffle | 2.42567 | 1.66995 to 3.18755 |
| final_symmetric | product | 0.13907 | reference |
| final_symmetric | credit | 0.14308 | 0.00071 to 0.00792 |
| final_symmetric | features | 3.95066 | 2.59617 to 5.81282 |
| final_symmetric | error | 0.1523 | 0.00813 to 0.01878 |
| final_symmetric | shuffle | 2.42566 | 1.66985 to 3.18760 |

At the H2 checkpoint, ranking by returning credit alone slightly wins under a different aggregation that pools raw squared errors across all six layers (0.14235 vs 0.14342). The product advantage over credit alone is sensitive to layer weighting. Error and shuffled rankings are worse under both aggregations.

## Stress checks

Replaying the H1-A masks to just before step 45 gave a Conv1 gradient norm of 17,464.95 with the historical three-example mask and 3.17 with full KP. Over 128 draws on that same batch, the candidate ranged from 2.06 to 5.45 with a median of 3.14. It retained 9 to 21 examples. Different counts and different choices both contribute.

At the H2 final weights, 1406 complete training batches retained between 5 and 24 rows, averaging 13.81. The largest sampled-to-dense gradient norm ratio across convolutional layers was 1.814. The remaining batch had eight examples and retained 8. This does not preclude smaller samples on a new learning trajectory.

## Reproducibility

From the repository root, replace DEST with a fresh output directory and run these modules in order. The scripts use the existing local H1-A, H2 and fixed KP artifacts.

~~~text
python -m ng_continuous.h2_energy DEST
python -m ng_continuous.h2_path_stress DEST
python -m ng_continuous.h2_rank_audit DEST
python -m ng_continuous.h2_energy_report DEST
~~~
