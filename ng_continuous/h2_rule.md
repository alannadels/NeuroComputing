# H2 — Full KP feedback with local stochastic plasticity

H2 tests whether the numerical instability of sparse transport can be avoided by separating the transport of teaching signals from the formation of local weight updates. VGG8B still sees the full batch of images and BatchNorm still uses all examples for its forward and backward calculations. There is no change to the forward computation.

## Local rule

For affine layer \(i\), let \(G_j\) be example \(j\)'s signed contribution to its ordinary full KP gradient, including the usual \(1/B\) loss normalization. The frozen local operator forms these contributions from eligibility and the incoming teaching signal. The layer estimates their magnitudes with

\[
r_j=\|x_j\|_2\|M_j\|_2,\qquad
\tau=\sqrt{\frac{1}{B}\sum_{j=1}^B r_j^2}.
\]

For a bias, the input norm includes an extra constant coordinate per spatial site. This score is the exact outer-product norm in a linear layer. In a convolution, it ignores spatial cancellation and overlapping patches. Computing exact per-example weight updates to choose participants would already perform the work we want to skip.

The modeling choice is to keep an admitted contribution's rescaled score at most the larger of its original score and this layer's RMS. This is a local scale constraint. The smallest positive probability satisfying \(r_j/p_j\leq\max(r_j,\tau)\) for each positive score is

\[
p_j=\min(1,r_j/\tau).
\]

A zero score gives a zero contribution and is skipped, including the all-zero case. There is no learned controller, price, quota, minimum trace count or epoch schedule. This is one choice of local normalization. KP alone does not prescribe it. The expected number of updates is \(\sum_j p_j\) and can vary independently at every affine layer. Equal nonzero scores give full participation. Concentrated scores typically reduce participation. Batch size enters through the empirical distribution, so increasing it need not change the participation fraction monotonically.

## Transport and update

Full transport uses all examples, with independent KP feedback matrices at initialization. Conditional on the full local inputs and drives, sample independent binary indicators \(z_j\) with probabilities \(p_j\). Apply the frozen affine weight operator to just the selected input rows, with drives scaled by \(1/p_j\).

\[
\widehat G=\sum_{j:p_j>0}\frac{z_j}{p_j}G_j,\quad
\mathbb E[\widehat G\mid x,M]=\sum_j G_j,\quad
\mathbb E\|\widehat G-G\|_F^2=\sum_{j:p_j>0}(1/p_j-1)\|G_j\|_F^2.
\]

There is no extra division by the number selected. Full credit uses the original unscaled drives. The conditional identity holds even with coupled BatchNorm rows because sampling happens after the teaching signals are determined. Training trajectories and accuracy can still differ. A layer with zero contributions receives a zero gradient, and momentum and KP decay keep advancing.

## Scope and accounting

Participation here means participation in computing the affine weight gradient. Every example is still processed for feedback transport, BatchNorm and the forward pass. This first implementation also retains all the activations needed to compute scores. It cannot save activation memory by omitting examples. Data-dependent index extraction and tensor gathers add GPU overhead. Reducing multiply-accumulates does not imply lower energy.

The training estimate includes all forward affine MACs, all KP transport MACs, selected affine weight MACs, and a conservative operation allowance for scoring and reweighting. Elementwise work, indexing, data movement, normalization and optimizer work are not exhaustively represented by MACs. Training energy is measured from GPU power. Memory is peak PyTorch allocation. The per-example identity concerns affine gradients and does not claim a strategic equilibrium.

