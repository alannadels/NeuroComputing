# CIFAR ResNet-18 paired experiment

The queue runs BP and Neuron Games sequentially on one GPU for seeds 1, 2 and 3. Seed 2 reverses arm order. Each seed runs CIFAR-10 for 50 epochs and CIFAR-100 for 200. The split is 45k training, 5k validation and 10k test. Each epoch uses 351 shuffled batches of 128, dropping the remainder. Only final weights are tested.

The torchvision ResNet-18 uses a 3×3 stride-one stem, no initial pooling, four stages with two basic blocks each and global average pooling. Both arms use FP32, identical seeded initialization, split, permutation, crops and flips, SGD with 0.9 momentum and a cosine schedule starting at 0.1. Both receive the same decoupled decay of 0.0001 per step on weights with feedback counterparts. This differs from the older VGG BP control. Compare within this experiment.

The shared controller from the sibling NeuroComputing-cifar-clean checkout observes all 20 convolution sites, including the three projection shortcuts. Every nine steps it chooses 64, 96 or 128 rows for the local update. The forward batch and BatchNorm statistics cover 128 images. KP feedback follows the SGD delta. The symmetric full-batch preflight compares logits and all parameter gradients with autograd. Production feedback starts random.

## Measurements

- **Test accuracy** uses final weights. Epoch logs contain validation accuracy.
- **Energy** integrates NVML board power at 20 Hz during synchronized training, excluding validation and test. Other GPU activity can bias this reading.
- **Training MACs per image** use forward cost F from measured layer shapes and first convolution cost L. Each batch costs F + (rows / 128) × (2F − L) per image, including projection convolutions and the classifier. This is a dense direct-convolution estimate, excluding pointwise operations, normalization, pooling, optimizer and controller overhead. Inference MACs match between arms.
- **Peak memory** is the maximum over training epochs of torch.cuda.max_memory_allocated after resetting peak statistics each epoch. It includes resident training and validation images, model, feedback, gradients and optimizer state. Reserved allocator memory and external GPU usage are excluded.

## Commands

### FP32 previous-backward retention study

    neuron-games/.venv/Scripts/python.exe -u resnet18/retention.py $out
    python resnet18/retention_report.py $out --watch

Run the second command separately. Use a new output folder. The study uses seeds 4–9 with all six permutations of BP, original NG and retained NG for each dataset. It keeps the original end-of-batch SGD and KP updates. It does not use immediate updates or FP16.

The initial nine minibatches use 96 update rows. At the end of every ninth backward pass the controller incorporates the latest teaching-signal probes and selects the next window. A hard action mask excludes 128 rows. This caps the number of eligible examples, not total allocator bytes. All 128 examples still participate in convolutions, BatchNorm statistics and logits. Only the selected prefix is copied into separate FP32 learning caches. The retained block output is shared by the next block's main and projection paths. Extra copies count toward measured energy and peak memory but do not add convolution MACs.

Before training, a separate deterministic process checks bitwise logits, gradients and BatchNorm state against original NG at identical update sizes. It also checks storage sizes and decision timing. Each run logs every batch size in epochs.jsonl. The runner checks the nine-step windows and initial parameter hashes.

Evaluate the four metrics against both controls. A strict win over BP needs higher test accuracy and lower energy, MACs and peak memory. To preserve NG's existing performance, check that retained NG does not regress on test accuracy, energy or MACs versus original NG. No accuracy tolerance is assumed. The final paired sign tests are exploratory per metric. With six seeds even six wins give a minimum two-sided p of 0.03125 before correction for multiple comparisons. Runs share one device, and the peak-memory result is specific to this setup.

### NG cache precision experiment

ResNet-18 accepts `--ng-cache-dtype fp32` (default) or `--ng-cache-dtype fp16` in run.py. FP16 affects only convolution outputs that NG saves for local BatchNorm updates. The selected rows are converted back to FP32 before use. Forward activations, BatchNorm statistics, feedback, parameters and optimizer state stay in FP32. Conversion costs energy but adds no convolution or matrix MACs. Rounding can change gradients and future controller decisions.

Use memory.py without arguments to compare forward logits and gradient differences at 64, 96 and 128 rows and profile synthetic batches. These probes exclude resident dataset tensors. For the complete test, use a fresh output directory and run the following command.

    neuron-games/.venv/Scripts/python.exe -u resnet18/memory.py --benchmark $out

This runs 18 jobs and rotates arm order across seeds. The arms are BP, NG with FP32 cache and compact NG with FP16 cache. Each uses the same input pipeline. Both NG controllers choose independently. Each completed run updates comparison.md with test accuracy, energy, MACs and memory. Compare compact NG with both controls to see how much of the original savings it retains.

### Original two-arm comparison

From NeuroComputing in PowerShell, set $out to the run directory. A new directory starts a new experiment. The queue skips finished runs and refuses to overwrite incomplete folders. Keep the sibling clean checkout and recurrent-lif/energy.py available.

    neuron-games/.venv/Scripts/python.exe resnet18/run.py check
    neuron-games/.venv/Scripts/python.exe -u resnet18/run.py queue --out $out
    python resnet18/report.py $out

The optional report flag --watch refreshes comparison.md every 30 seconds for a queue redirected to queue.log. It stops after 12 runs or 30 minutes without log activity. Each arm saves config.json, epochs.jsonl with all batch sizes, final.pt and results.json.
