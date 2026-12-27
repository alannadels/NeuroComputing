# VGG8B · CIFAR-10 · batch 32 · seed 7

50 epochs per arm. The previous BP, frozen V1 and fixed KP results were reused after checking their configuration, initialization, training order and learning rates. Seven new runs used the same protocol. The 91.5% target uses a trailing three-epoch mean on the validation split. Test accuracy is measured at epoch 50. Resource totals are for training and exclude evaluation.

| Arm | Test % | kJ | PMAC | Peak MiB | Seconds | Hit epoch | kJ to hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| bp | 93.31 | 111.01 | 6.4002 | 492.8 | 412.1 | 44 | 97.72 |
| v1 | 91.81 | 83.76 | 3.9142 | 471.8 | 332.7 | 50 | 83.76 |
| kp_fixed | 91.85 | 81.10 | 3.9142 | 399.5 | 315.1 | 50 | 81.10 |
| fixed_head | 92.22 | 81.44 | 3.9164 | 399.5 | 317.2 | 49 | 79.81 |
| two_phase | 92.04 | 83.06 | 3.9142 | 459.5 | 322.2 | 50 | 83.06 |
| v3 | 91.80 | 78.84 | 3.9094 | 394.8 | 315.8 | 49 | 77.26 |
| v3_fixed | 91.84 | 79.04 | 3.9094 | 392.5 | 314.3 | 49 | 77.47 |
| v3_sym | 91.79 | 76.66 | 3.9094 | 359.7 | 301.0 | 50 | 76.66 |
| v3_shuffle | 91.91 | 78.48 | 3.9094 | 392.7 | 311.4 | 49 | 76.91 |
| v3_sym_fixed | 92.07 | 76.47 | 3.9094 | 359.7 | 298.8 | 48 | 73.40 |

## Reading the comparisons

- kp_fixed spreads V1’s total rows per layer evenly over full batches. fixed_head preserves those convolution budgets and uses every example at both linear layers. two_phase matches V1 totals separately over epochs 1–15 and 16–50.
- V3 uses the existing KP update and samples 32 weight coordinates per affine every 36 steps. The controller estimates variance of eligibility times teaching drive relative to update strength. It pools adjacent layers to respect nesting and rounds within 41.7% of full learning MACs and 45% of full eligibility bytes. Both limits were chosen for this experiment. They exclude the forward computation and controller overhead. The PMAC column includes the forward computation and sampled update contractions. Measured energy and time include online overhead.
- V3 has no epoch-dependent participation switch. No layer is forced to use the whole batch. Initialization uses equal values. Epoch 15 belongs to V1 and its two-phase ablation.
- v3_fixed redistributes V3’s schedule totals uniformly. v3_shuffle permutes entire full-batch allocation vectors. Short final batches retain their original counts. v3_sym and v3_sym_fixed use symmetric feedback with the corresponding V3 schedules and the same prefix operators. They are distinct from standard BP. Replays are retrospective and exclude the cost of acquiring schedules.
- The test-accuracy difference between changing and fixed counts under KP minus the same difference under symmetric feedback is +0.24 percentage points. It is descriptive only. The symmetric arms replay the KP-derived schedules. No independent optimization of their controller was attempted.
- This is one exploratory seed with prior exposure to test results. A claim of generalization needs fresh seeds. Energy and peak memory are hardware-specific, and small differences can reflect run-to-run variability.
