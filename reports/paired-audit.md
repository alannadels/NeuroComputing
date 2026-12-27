# Neuron Games paired audit

All comparisons put BP or BPTT first and NG second. Run `python recurrent-lif/audit_pairs.py` from NeuroComputing to reproduce the three-seed means. The script checks matching initialization hashes and epoch counts. CNN files live under the sibling NeuroComputing-experiments/neuron-games/experiments/filter_trials_20261214/paired_cifar*_flat* folders. SNN files live in neuron-games/runs/shd-wisdm-100-20261217-110148.

| Task | Accuracy % | GPU kJ | Training MMAC/example | Peak allocated MiB |
|---|---:|---:|---:|---:|
| CIFAR-10, 50 epochs | 91.39 → 92.32 | 108.69 → 91.19 | 2750.18 → 2276.06 | 1269.9 → 1206.3 |
| CIFAR-100, 200 epochs | 70.19 → 74.46 | 429.59 → 336.94 | 2750.46 → 2131.69 | 1272.1 → 1208.7 |
| SHD, 100 epochs | 76.41 → 75.10 | 13.72 → 5.03 | 22.83 → 29.48 | 2868.9 → 2940.8* |
| WISDM, 100 epochs | 81.47 → 70.52 | 84.83 → 41.38 | 59.15 → 55.10 | 697.3 → 649.6* |

CNN scores use final test weights. SHD uses test accuracy at best validation. WISDM uses the highest validation accuracy on shuffled windows. The last epoch gives 81.28% → 70.37%. Windows overlap 50% and the normalization includes validation data. For a generalization claim, use the existing subject splits in data.wisdm, fit normalization on training subjects only and reserve the test subjects for final evaluation.

CNN energy covers training. SNN board power is sampled at 20 Hz through training, validation and checkpoint writes. These are fixed-duration comparisons by epoch count. Compare energy at matched accuracy separately.

## Metric definitions

* Peak is PyTorch CUDA max_memory_allocated, including resident tensors. CNN uses the mean of the three per-run maxima of train_peak_mem_mib. Starred SNN values come from fresh seed-1 profiling with resident data and optimizer state, since historical logs omitted memory. Avoid comparing memory across datasets.
* The CNN trainer in src/neuron_games/cnn/train.py multiplies each layer's dense forward MACs by the nonzero input fraction. On final validation this proxy falls from 471.04 to 460.37 MMAC on CIFAR-10 and 489.17 to 417.08 on CIFAR-100. Dense inference is unchanged.
* Training estimates count direct padded convolutions and matrix products. They exclude pointwise operations, optimizer work, pooling and normalization. They are algorithmic counts, independent of GPU kernel choice. For forward cost F and first layer cost L, use F + r(2F − L). BP uses r = 1. NG uses the saved mean fraction of 128 rows selected every nine steps for both feedback and weight updates.
* SNN estimates include dense time traces even on sparse inputs. BPTT skips raw input gradients and the initial constant recurrent input gradient. WISDM includes the NG bias trace contraction. SHD's original trace costs 100² × 828 MACs. Applying the transpose to the modulator costs 100² × 128 instead.

## Seed-1 pilots

Run with neuron-games/.venv/Scripts/python.exe from the project root. The scripts use the adjacent clean CIFAR worktree, local SSC files and the original SHD/WISDM data path (override with --data). Each JSONL row contains validation, training peak and joules. CNN joules are per epoch. SNN joules are cumulative including validation. Short runs are for selection only.

- `recurrent-lif/cnn_pilot.py --epochs 3` uses three blocks of 3×3 and 1×1 convolutions with pooling and a linear head. CIFAR-10 validation reached 27.34% → 28.02%, training energy 1371 → 1179 J, mean training MMAC 345.23 → 268.81 and peak 445.9 → 479.1 MiB. The three-epoch cosine schedule and low absolute scores limit extrapolation.
- `recurrent-lif/profile_pairs.py SHD --epochs 2` compares BPTT, NG and reverse traces. The latter passed a synthetic full-batch gradient check and reduced NG to 22.48 MMAC and 2872.9 MiB. Epoch-two validation differed (25.50% original, 24.38% reverse), so retest longer before substitution.
- `recurrent-lif/profile_pairs.py SSC` uses the official train/validation files, 100 bins over the first second and 35 classes. The initial two-arm run reached 38.42% → 25.89%, 1388 → 548 J and 5800.6 → 5864.0 MiB after one epoch. The updated script also runs reverse traces. Test labels were unused.
- `recurrent-lif/profile_pairs.py WISDM --epochs 5` reached 61.64% BPTT, 51.36% NG and 44.52% using normalized products of current forward weights for direct feedback. Energy was 4541, 2212 and 2282 J respectively. The variant requires weight transport and trails fixed feedback. Keep the original as the control.

## Dataset priorities

The two CIFAR datasets support a scoped VGG8B claim. Add a distinct domain such as SVHN before claiming broader transfer and disable horizontal flips for digits. [Nøkland and Eidnes](https://arxiv.org/abs/1901.06656) provide a local-learning comparison. [Zenke Lab](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/) provides SHD and SSC. Prioritize SSC replication and a subject-disjoint WISDM evaluation before adding an event camera task.
