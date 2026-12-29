# Evidence and provenance

[Handoff](../../NEURON_GAMES_HANDOFF.md) · [Research references](REFERENCES.md) · [Operators](UNIFIED_OPERATORS.md)

The branch carries the general learning rule and research notes. The experiment-specific training programs, data, model weights and raw diagnostic files remain in the original local workspace. The record identifiers below name those local sources and give their SHA-256 digests. A digest allows a collaborator with the corresponding file to check its identity. It cannot recover the data or independently verify an accuracy claim. For the older VGG8B comparison the [original audit](../../scripts/check_h3_handoff.py) works from the repository alone.

## What was checked

The local comparison audit covered seven complete 50-epoch histories for the same initial parameter hash and split hashes. For every epoch it compared data order, augmentation state and learning rate with the reference, checked validation numerators and rolling means, and verified monotone cumulative work. It recomputed 56 threshold crossings and the shared run's MAC total from 70,350 per-batch source counts. The original pilot preflight exercised 108 sampling cases and compared packed versus explicit returns on both full and tail batches. Raw checkpoint inference was outside this audit.

### Energy to the same validation target

Each entry shows the first epoch and cumulative training kJ for a three-epoch validation mean at or above the column threshold. A dash means that the run missed the threshold within 50 epochs. Only 94% was the primary target of the shared pilot. These entries describe seed 301, batch 32, ResNet-18 on CIFAR-10.

| Method | 90% | 92% | 93% | 93.5% | 94% |
|---|---:|---:|---:|---:|---:|
| Shared H3 | 40 / 101.47 | 47 / 117.26 | 48 / 119.52 | 49 / 121.85 | 50 / 124.16 |
| Compact H3 | — | — | — | — | — |
| Ordered fixed KP | 42 / 102.84 | 48 / 117.53 | 50 / 122.44 | — | — |
| Scored fixed KP | 40 / 96.80 | 48 / 116.12 | 49 / 118.53 | — | — |
| BP | 39 / 113.52 | 45 / 130.98 | 48 / 139.69 | 49 / 142.59 | 50 / 145.50 |
| Dense KP | 36 / 111.38 | 46 / 142.26 | 47 / 145.35 | 48 / 148.44 | 49 / 151.53 |
| Full-row H3 q1 | 38 / 118.00 | 46 / 142.81 | 48 / 149.02 | 49 / 152.12 | 49 / 152.12 |

### Earlier compact training runs

The following are final test percentages from the archived three-seed comparison. Only the compact learning pathway was tested here. The fixed-count rows were experimental controls.

| Seed | Ordered H3 | Ordered scored fixed KP | Random-order scored fixed KP | BP |
|---|---:|---:|---:|---:|
| 301 | 89.26% | 93.24% | 92.89% | 93.49% |
| 302 | 92.71% | 93.20% | 92.91% | 93.64% |
| 303 | 91.91% | 93.43% | 92.63% | 94.08% |

### Cross-task transfer screen

The opening 256 batches of 32 examples are averaged across seeds 211–213 for the ordered adaptive arm. These percentages measure source participation in the compact sampler. They do not measure shared-credit generalization or convergence.

| Model | CIFAR-10 | CIFAR-100 |
|---|---:|---:|
| vgg8b | 65.6% | 66.9% |
| resnet18 | 60.6% | 69.4% |
| mobilenetv2 | 53.9% | 69.9% |

### Offline findings

The [handoff](../../NEURON_GAMES_HANDOFF.md) summarizes the diagnostic sequence. Agreement predicted a sampled update's distance to dense KP more consistently than the held-out benefit of additional rows. Score ordering reduced draw-to-draw variation in scalar approximation error, with no general guarantee of better optimization. The layer probes implicated compact cross-example reductions and motivated the omitted-group mean. Squared bias fractions are conditional on the frozen states. Repeated use of the same endpoints to choose variants limits statistical claims.

## Local source register

The final pilot used Windows, Python 3.12, torch 2.11.0+cu128, torchvision 0.26.0+cu128, NumPy 2.5.4, nvidia-ml-py 13.615.71 and an RTX 5080. Portable manifests replace original absolute paths with repository-relative labels. All paths below refer to the source workspace. The original training code is listed for provenance only.

### Record 1

`reports/h3_collective/README.md`

SHA-256 `72d083325996f2f1f1e98889dc283abda06c8bbae49a9f28f5b0a8fcd7f10934`

### Record 2

`neuron-games/runs/resnet18-c10-b32-s301-shared-credit/comparison.csv`

SHA-256 `630774db5693de727014ac4367b5b768a72a86c5ca8cb930822753c97b12bfe9`

### Record 3

`neuron-games/runs/resnet18-c10-b32-s301-shared-credit/crossings.csv`

SHA-256 `5cc28271f999e641d73607aa1fc90d13b3dece601fe7b0c1e8cc59006c54a50c`

### Record 4

`neuron-games/runs/resnet18-c10-b32-s301-shared-credit/analysis_checks.json`

SHA-256 `c8a335550df8dd6757d9e1d8f0c3912e12b817bb54370d0780e50b96dea3ba63`

### Record 5

`neuron-games/runs/resnet18-c10-b32-s301-shared-credit/matched_energy.csv`

SHA-256 `585233cbf92fc8eac8a01b01343980cf53b9c116c95c209b7a6072a56acb7d06`

### Record 6

`reports/offline_agreement_01/README.md`

SHA-256 `17dfdd2280afb8ef32ee9766d0a40a53fe3de3c8bed5e6fc6f18ccb2a4fe8b67`

### Record 7

`reports/h3_fidelity_resweep/README.md`

SHA-256 `2fe82156e3e00568ac3ddd9a3a4c284d35f3174a6961892368340249e815fc5e`

### Record 8

`reports/track_b_prox/README.md`

SHA-256 `2a18e5673e072c111b129087391805ad01165e85a3f04dc6496a416976d3e7da`

### Record 9

`neuron-games/runs/vgg8b-h3-candidates-20261227-s101/report.md`

SHA-256 `a93257968253d0cd60d386e8882b72b8861698b6b17e0fc9b1ba9ce3bb62c8b6`

### Record 10

`neuron-games/runs/h3-transfer-20261227-s211-213/report.md`

SHA-256 `6e5d7b3366ff20be5c057982b27ae24249d04e441a8621462531cf6e8005a63c`

### Record 11

`neuron-games/runs/h3-transfer-plans-20261227/resnet/summary.csv`

SHA-256 `70daf64188fd9581683aa42dfa37640c54e4f9bc69593e14e6f1eaba9ac2a525`

### Record 12

`neuron-games/runs/resnet18-c10-b128-e200-s301-303/summary.csv`

SHA-256 `ae1f67358d98460bc9fa2b23a92b5669f80485b6f2678bf82bd02ae9d84bb0be`

### Record 13

`neuron-games/runs/resnet18-c10-b32-s301-agc016/comparison.csv`

SHA-256 `125b4f8906f6e6317920fd7d616a0fadcfed0b48f4c21fb4e6e44c2222b3c149`

### Record 14

`neuron-games/runs/resnet18-c10-b32-s301-power-kp/README.md`

SHA-256 `601803e667683f37548fe007ded4c25ea1551af3532be2d9d59a0070ebe18db8`

### Record 15

`neuron-games/runs/resnet18-c10-b32-s301-full-row/README.md`

SHA-256 `add51081f218ab6d690fc132fe92231f7f14ca3de48a8a12b552639e7556db08`

### Record 16

`neuron-games/runs/resnet18-c10-b32-s301-selected-plasticity/README.md`

SHA-256 `97d1b2f7433442d2c8e2b46961e7030cc15f2b6cffeb1bba5881271a7fc54574`

### Record 17

`neuron-games/runs/resnet18-c10-b32-s301-spatial-mean/README.md`

SHA-256 `f27eedd2c98baad97b0c2d2b4fe79b5e0d47437132028a23214a678da9433d5a`

### Record 18

`reports/h3_credit_paths/README.md`

SHA-256 `4d1cceb830bedd25705693fdacd97eafdadd9278377aad50a7a0aee3ddd3962d`

### Record 19

`reports/h3_neuron_competition/README.md`

SHA-256 `f0b922d550909fbc6e709d0b7579c73120644369e5103f7520d9319d84a8750a`

### Record 20

`reports/h3_structural/bias.csv`

SHA-256 `3037b90c28cec842514bb34448a8ce420cf8175cb7b7a9927f831eeb67ac2403`

### Record 21

`reports/h3_layer_cost/README.md`

SHA-256 `9843783c83ba4d012824d96e85dac33bd1c9f2ca950e08f7bbb094a046b5aecb`

### Record 22

`neuron-games/runs/resnet18-c10-b32-s301-shared-credit/protocol.portable.json`

SHA-256 `1ed24c8433586478aeea9c7d1cc01f0f6f14e5551c2e4dc21cdbcc8be7a385a8`

### Record 23

`ng_continuous/h3_transfer_long.py`

SHA-256 `b0e63afd0e9b8f5b5bd9b4434dbd549e21c429ce9c2f6f81aa4ce9140c1ae307`

### Record 24

`reports/h3_neuron_competition/GPU_PROFILE.md`

SHA-256 `c651563b2abca02a8c47069667b0a80992cfe3d428bd25e4add35fe2afccf21a`

### Record 25

`reports/h3_collective/combined.csv`

SHA-256 `015bb2b5e34f273459195f0ef4acd7b6c5094afa7eb4303033bce698b7dbc29e`

### Record 26

`neuron-games/runs/resnet18-c10-b32-s301-spatial-mean/selection.md`

SHA-256 `dd2fdb85f57f744e5f95ff3f2bbd3c8027be4f15cc825e93a2d5e960d1e46a6b`

### Record 27

`ng_continuous/h3_shared_credit.py`

SHA-256 `bba9f933f4fe71425d05333cd776b4ea7d5994db2cdcb02821a3f31708ecdb0b`

### Record 28

`ng_continuous/h3_resnet_full_row.py`

SHA-256 `1d68c84b739e5c1a557b8235cbaf3f9b6f74546b804c6e6719a7cf1721747374`

### Record 29

`ng_continuous/h3_candidate_game.py`

SHA-256 `10090a861caa3528332841f35ef69b2865286eaf0e3cb60e632fa282d202f4cf`

### Record 30

`ng_continuous/h3_transfer.py`

SHA-256 `c375bc9c5aa6f79cce56b4b3ed928315a8baf2f5be923ccfcc019ba9904188d4`

### Record 31

`neuron-games/runs/resnet18-c10-b32-s301-shared-credit/trajectory.csv`

SHA-256 `0a078c2938f20d2760c086090b3f4fd0c5db006a7e16494b4402fa4fcefb5475`

### Record 32

`neuron-games/runs/h3-transfer-20261227-s211-213/metrics.csv`

SHA-256 `2df8b7792b3b6c5fe91550f6c4042b29bd033ae2615fc37192b2d6820a952859`
