# ResNet-18 saved activation experiment

Only completed triplets enter the means. MACs are estimated per training image. Positive savings favor compact NG. The controller chooses its own sizes in each NG arm.

## CIFAR10

| Seed | Arm | Test % | kJ | MMAC | Peak MiB |
|---|---|---:|---:|---:|---:|
| 1 | bp | 92.31 | 76.58 | 1664.50 | 877.46 |
| 1 | ng | 92.03 | 59.18 | 1266.51 | 961.43 |
| 1 | compact | 92.30 | 64.90 | 1318.84 | 848.74 |
| Mean | bp | 92.31 | 76.58 | 1664.50 | 877.46 |
| Mean | ng | 92.03 | 59.18 | 1266.51 | 961.43 |
| Mean | compact | 92.30 | 64.90 | 1318.84 | 848.74 |
| Gain | compact vs bp | -0.01 pp | +15.25% | +20.77% | +3.27% |
| Gain | compact vs ng | +0.27 pp | -9.68% | -4.13% | +11.72% |

## CIFAR100

| Seed | Arm | Test % | kJ | MMAC | Peak MiB |
|---|---|---:|---:|---:|---:|
| 1 | bp | 75.62 | 305.91 | 1664.64 | 882.94 |
