# Neuron Games V4 · VGG8B on CIFAR-10

Batch 32, seed 7, 50 epochs. Six verified prior results and eight new trials. All runs share the initialization, training data order, augmentation seed, learning rate and momentum schedule. No new hyperparameter tuning was performed. The target is the first trailing three-epoch validation mean of at least 91.5%. Test is evaluated at epoch 50. Missing targets are marked with a dash.

| Arm | Test % | kJ | PMAC | Peak MiB | Seconds | Hit epoch | Hit kJ | Hit PMAC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bp | 93.31 | 111.01 | 6.4002 | 492.8 | 412.1 | 44 | 97.72 | 5.6322 |
| v1 | 91.81 | 83.76 | 3.9142 | 471.8 | 332.7 | 50 | 83.76 | 3.9142 |
| kp_fixed | 91.85 | 81.10 | 3.9142 | 399.5 | 315.1 | 50 | 81.10 | 3.9142 |
| fixed_head | 92.22 | 81.44 | 3.9164 | 399.5 | 317.2 | 49 | 79.81 | 3.8381 |
| two_phase | 92.04 | 83.06 | 3.9142 | 459.5 | 322.2 | 50 | 83.06 | 3.9142 |
| v3 | 91.80 | 78.84 | 3.9094 | 394.8 | 315.8 | 49 | 77.26 | 3.8312 |
| v4 | 92.00 | 83.12 | 4.1770 | 428.0 | 329.2 | 49 | 81.42 | 4.0914 |
| no_demand | 91.73 | 79.60 | 3.9053 | 399.3 | 319.3 | 49 | 78.00 | 3.8271 |
| no_credit | 91.77 | 82.92 | 4.2029 | 426.9 | 328.9 | 48 | 79.61 | 4.0345 |
| no_competition | 92.01 | 81.39 | 4.0455 | 397.3 | 320.0 | 49 | 79.77 | 3.9644 |
| v4_fixed | 91.85 | 81.21 | 4.1770 | 398.9 | 322.2 | 48 | 77.96 | 4.0099 |
| v4_shuffle | 92.28 | 82.86 | 4.1770 | 426.5 | 323.4 | 48 | 79.55 | 4.0099 |
| v4_sym | 91.88 | 80.86 | 4.1770 | 392.1 | 314.3 | 49 | 79.21 | 4.0914 |
| v4_sym_fixed | 91.81 | 79.47 | 4.1770 | 363.1 | 312.6 | 48 | 76.32 | 4.0099 |

## How the controller works

V4 reuses the V3 update probes, KP transport and universal operators. Only learning counts change. Every 36 optimizer steps the controller randomly selects a global request comparison or one layer’s bid comparison. It uses one of two randomly assigned allocations for 24 steps. It returns to the pre-action central policy for the next 12 and observes mean training loss from those ordinary forward passes. No validation or test data enter the controller.

The advantage estimate is twice the random sign times predicted minus observed loss. The predictor is an exponential moving average computed before the action. The controller scales and clips the signal, subtracts an incremental work and storage charge, then updates a global demand offset or a layer bid. The estimated sampling uncertainty also affects work requests. Competing bids are resolved under nested count constraints. An intervention on one bid can change other counts, so the contrast concerns the resulting allocation. Short-term loss is noisy and does not establish a long-term accuracy effect.

41.7% is the initial backward-work reference. 45% is the hard cap on retained eligibility bytes relative to retaining every row, separate from actual peak device memory. V4 uses no epoch switch. The full batch always goes through the network. Direct affine MACs and sampled update contractions are counted. Scalar controller operations and loss evaluation are outside this MAC estimate but included in training time and energy. No energy is charged to offline replays for acquiring their schedules.

## Controls

- bp, v1, kp_fixed, fixed_head, two_phase and v3 are previous paired trials. fixed_head holds V1’s retrospective mean convolution counts and trains both linear layers on the full batch. two_phase matches separate totals before and after epoch 15.
- no_demand keeps the 41.7% work request constant. no_credit retains exploration and uncertainty-based estimates but disables reward-driven bid and demand updates. no_competition scales a single fixed layer profile with global demand. Component removals can change total cost.
- v4_fixed preserves V4’s layer totals with integer rounding. v4_shuffle permutes full-batch count vectors. v4_sym and v4_sym_fixed replay dynamic and fixed counts with symmetric transport and the same prefix operators. These are retrospective controls, distinct from conventional autograd BP.
- Use results.csv for absolute costs, participation.csv for full-batch counts and epoch work shares, epochs.csv for training curves, and each online arm’s decisions.jsonl for randomized probes. With one previously examined seed, small differences are exploratory. Compare fresh paired seeds before drawing general conclusions.
