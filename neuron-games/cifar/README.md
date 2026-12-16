# Neuron Games on CIFAR

This branch isolates VGG8B, the Kolen-Pollack learning rule, the shared plasticity budget and the CIFAR loaders. The training entry point also runs standard backprop on the same model. No historical run, checkpoint or external source tree is needed.

## Run

Use Python 3.12 with PyTorch and torchvision for your device. The original runs used PyTorch 2.11 and torchvision 0.26. From this directory run the following commands.

    python -m pip install -r requirements.txt
    python train.py cifar10 --download --smoke
    python train.py cifar10 --seed 1
    python train.py cifar100 --download --seed 1
    python train.py cifar100 --method bp --seed 1
    python -m unittest -v

Use --download once per dataset on a fresh clone. The local worktree already has both extracted datasets under data/raw. Use --data to select another cache. The data is excluded from Git.

## Protocol

CIFAR-10 defaults to 50 epochs and CIFAR-100 to 200. Both use 45,000 training examples, 5,000 validation examples and the official 10,000-example test set. The training loader drops incomplete batches. Use the same seed for paired initial weights and train/validation splits. Training uses SGD, momentum 0.9, initial learning rate 0.1 and cosine decay.

Every forward pass sees 128 images. Every nine steps, six convolutional layers vote for a shared update size of 64, 96 or 128. Their local reward tracks changes in sampled teaching-signal power. The price represents relative work, not measured energy. The selected prefix of each shuffled batch drives the local updates. BatchNorm uses the full forward statistics and selected-row backward reductions. KP feedback tracks optimizer deltas with decay 0.0001. Standard backprop uses all 128 examples without KP decay.

The runner prints validation accuracy and final test accuracy. It deliberately omits experiment orchestration, energy telemetry, checkpoint storage and older learning variants.
