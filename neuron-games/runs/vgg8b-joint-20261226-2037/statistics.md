# H3 paired comparisons

Three paired runs per method, with seeds 7, 8 and 9. Each difference subtracts the control from the first method. Accuracy is in percentage points. Negative resource differences mean the first method used less.

The 95% intervals and two-sided t tests assume independent, normally distributed seed differences. With three pairs this assumption is difficult to assess. The exact two-sided sign test uses only the direction of each nonzero difference under equal probabilities of winning and losing. Its smallest possible p value with three nonzero pairs is 0.25. It tests a different hypothesis from the paired t test.

These are exploratory, unadjusted comparisons. The same test set and seeds have been used repeatedly. Seed 7 informed the H3 exponent choice. GPU variability across sessions and alternative hyperparameters are outside these intervals. Failure to detect a difference does not establish equivalence.

The interaction subtracts the adaptive gain under symmetric feedback from the adaptive gain under KP, using the 13-row fixed controls.

## Test accuracy

| Method | Control | Seed 7 | Seed 8 | Seed 9 | Mean | 95% paired t interval | Two-sided t p | Sign p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H3 KP | Fixed KP | +1.10 | +0.08 | +1.19 | +0.79 | -0.74 to +2.32 | 0.1567 | 0.25 |
| H3 KP | Fixed sym 13 | +0.69 | +0.02 | +1.18 | +0.63 | -0.82 to +2.08 | 0.2018 | 0.25 |
| H3 KP | Fixed sym 16 | +0.65 | -0.15 | +0.76 | +0.42 | -0.81 to +1.65 | 0.2806 | 1.00 |
| H3 KP | H3 symmetric | +2.03 | +1.08 | +0.52 | +1.21 | -0.69 to +3.11 | 0.111 | 0.25 |
| H3 KP | Random KP | +1.18 | +0.45 | +1.92 | +1.18 | -0.64 to +3.01 | 0.1081 | 0.25 |
| H3 KP | BP 32 | -0.27 | -1.56 | -0.52 | -0.78 | -2.48 to +0.92 | 0.1858 | 0.25 |
| H3 KP | BP 16 | -0.31 | -1.16 | -0.06 | -0.51 | -1.94 to +0.92 | 0.2652 | 0.25 |
| Joint KP | H3 KP | +0.55 | -2.16 | -0.33 | -0.65 | -4.08 to +2.79 | 0.5029 | 1.00 |
| Joint KP | Fixed sym 16 | +1.20 | -2.31 | +0.43 | -0.23 | -4.81 to +4.36 | 0.8512 | 1.00 |
| Interaction | 13-row fixed pair | +2.44 | +1.14 | +0.53 | +1.37 | -1.05 to +3.79 | 0.1355 | 0.25 |

## Training energy in kJ

| Method | Control | Seed 7 | Seed 8 | Seed 9 | Mean | 95% paired t interval | Two-sided t p | Sign p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H3 KP | Fixed KP | -0.03 | +2.52 | +1.40 | +1.30 | -1.88 to +4.47 | 0.2215 | 1.00 |
| H3 KP | Fixed sym 13 | +3.07 | +5.31 | +5.24 | +4.54 | +1.38 to +7.71 | 0.02526 | 0.25 |
| H3 KP | Fixed sym 16 | -1.50 | -0.01 | -1.13 | -0.88 | -2.80 to +1.04 | 0.187 | 0.25 |
| H3 KP | H3 symmetric | -3.57 | -0.35 | +3.91 | -0.00 | -9.33 to +9.33 | 0.9995 | 1.00 |
| H3 KP | Random KP | +0.72 | +0.34 | +1.18 | +0.75 | -0.31 to +1.80 | 0.09253 | 0.25 |
| H3 KP | BP 32 | -29.74 | -27.86 | -28.50 | -28.70 | -31.09 to -26.31 | 0.0003736 | 0.25 |
| H3 KP | BP 16 | -53.80 | -51.92 | -51.01 | -52.25 | -55.77 to -48.72 | 0.0002459 | 0.25 |
| Joint KP | H3 KP | +1.31 | +6.65 | +1.08 | +3.01 | -4.81 to +10.84 | 0.2395 | 0.25 |
| Joint KP | Fixed sym 16 | -0.18 | +6.63 | -0.05 | +2.13 | -7.55 to +11.82 | 0.4435 | 1.00 |

