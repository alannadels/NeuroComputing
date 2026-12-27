# Frozen NG-V1 paired study

VGG8B on CIFAR-10. Each of 21 arms runs 50 epochs for batches 32, 64 and 80, seeds 7, 8 and 9. This is a new confirmation set. Seed 4 was exploratory and is excluded. The seed changes the 45k/5k split, initialization, order and augmentations, with common randomness within each pair. All 45,000 training examples are scheduled each epoch, with a short final batch. Only bp_small discards remaining examples before the network forward.

## Reference and fairness

The SHA256SUMS under ng_v1_frozen identifies the original source snapshot. The proposal does not change NG-V1. The launcher checks the manifest and records hashes of the external model, energy and data modules. All arms use the same SGD learning rate 0.1, cosine schedule, momentum 0.9 and per-step decay 0.0001 on affine weights excluding the first convolution. No arm receives extra optimizer tuning. BP has a matched full baseline, smaller-batch replay, full-forward loss masking, nested dense gradient masking and an efficient symmetric transport implementation. Replay controls know the frozen run’s counts. Their reported training energy excludes acquiring those counts. The online symmetric arm makes its own decisions and pays controller overhead.

## Arm key

| Name | Intervention |
|---|---|
| v1 | Frozen online KP, shared counts for 15 epochs then nested learning |
| bp | Conventional dense autograd, all examples |
| v2 | Previous marginal-utility controller, KP |
| sym_online | Same online NG-V1 policy and warmup with symmetric transport |
| bp_small | Standard autograd only on V1’s participating head prefix, same scheduled steps |
| bp_mask | Full native forward and dense autograd, loss restricted to the head prefix |
| kp_full | All examples everywhere with KP |
| kp_shared, sym_shared | V1 head prefix at every layer with KP or symmetric transport |
| kp_exact, sym_exact, bp_exact | V1 schedule replayed with different feedback implementations |
| kp_fixed, sym_fixed, bp_fixed | Constant per-layer counts with integer rounding to match column totals |
| kp_random, sym_random, bp_random | New randomized nested allocations conditioned on the same column totals |
| kp_shuffle, sym_shuffle, bp_shuffle | Reorder entire V1 allocation vectors across full batches |

The kp and sym prefixes use the same explicit prefix operators. Symmetric transport uses the current forward weights. Prefix BatchNorm reductions differ from conventional BP. The bp_exact, bp_fixed, bp_random and bp_shuffle controls use autograd and dense batch statistics, masking gradients at affine and BN outputs and rescaling at nested boundaries. They modify the training gradient and are charged dense compute. They are not ordinary BP. All nested masks select prefixes of the same shuffled training batch. No forward architecture is changed.

Fixed, random and shuffled schedules preserve every layer's total rows over 50 epochs and keep the short final batches unchanged. Random counts reserve two rows per layer. These are matched for direct affine MACs across the full horizon within the efficient implementation. They need not match peak memory, joules or early cumulative MACs.

## Reading the outputs

- protocol.json records the run order and configuration of every arm.
- absolute.csv gives one row per completed trial. test and best are percentages. best is the best rolling validation mean. Blank hit fields are misses.
- report.md gives means, sample SD of final test accuracy and hit counts. The denominator is completed trials per cell. Hit costs exclude misses. Compare costs on paired mutual hits and report all misses.
- summary.json preserves unrounded results. Each trial has its own epochs.jsonl, config.json, final.pt and, where applicable, schedule.npy or source.npy.
- The primary endpoints are epoch-50 test accuracy and train-only kJ, direct PMAC, peak allocated MiB including resident training data, and synchronized seconds. A secondary endpoint is the first trailing three-epoch validation mean at least 91.5%. Time and energy exclude evaluation. MACs omit elementwise operations and most controller bookkeeping. Probe overhead is included in elapsed time and energy.
- A strong result requires competitive test accuracy plus simultaneous improvements in energy, MACs and peak memory. A target hit alone does not establish final accuracy parity. Three paired seeds are exploratory evidence for small differences.

After an interruption the same module and run directory resume at trial boundaries. Only restart after verifying no active worker remains. Completed result.json files are reused. An interrupted trial restarts from epoch one.

