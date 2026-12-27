# Neuron Games paired study

1 of 97 trials recorded, including failures. Costs cover training only.
A hit requires a trailing three-epoch validation mean of 91.5% on CIFAR-10 or 70% on CIFAR-100.
For misses the costs cover the full run. Best is a validation mean. Test is final epoch only.
MACs count direct affine products and direction probes. Memory is peak PyTorch allocation including resident training data.

## Confirmation comparisons

Each row compares NG to the indicated control on a single paired seed. Negative cost changes favor NG.
Budget gap compares the best rolling validation scores within all three of the control’s first-hit resource limits, or its final limits on a miss.
A win requires both arms to hit, strictly lower NG costs for all three resources, and at least equal final test accuracy.

| Pair | Control | Test gap (pp) | Budget gap (pp) | kJ change | MAC change | Memory change | Win |
|---|---|---:|---:|---:|---:|---:|---|

## Paired means


## Individual trials

| Name | Batch | Best % | Hit | kJ | PMAC | MiB | Test % |
|---|---:|---:|---:|---:|---:|---:|---:|
| ng00 | 128 | 91.17 | miss | 58.44 | 3.392 | 892.4 | — |
