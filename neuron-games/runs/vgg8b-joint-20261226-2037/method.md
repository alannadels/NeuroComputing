# A coupled participation and feedback update for H3

This is an exploratory extension to H3 on VGG8B. It uses the full numerical forward pass, a dense classifier, the original KP update and the existing local convolution operators. Only the first classifier feedback matrix receives an additional update. The label “fixed symmetric” in this study means a fixed participation **count** with live, tied forward weights. Frozen random feedback is a separate hypothesis.

## Observable information

For the first affine classifier layer, let \(X\) be its matrix of feature rows, \(A=XW^\top+b\) the pre-normalization response, \(D\) the credit arriving at this affine layer, and \(M=DB\) the KP return before sampling. Center the rows of \(X,A\) to obtain \(X_c,A_c\), eliminating the common bias. All four quantities are available during learning.

\[
T=DA_c^\top,\qquad R=MX_c^\top-T=D(B-W)X_c^\top .
\]

The last expression explains the signal. The implementation computes the first difference using activations and messages. It never uses a reverse read of \(W\) in the joint arm.

Each row of \(R\) measures disagreement along directions the current batch can probe. A batch of 32 spans at most 31 centered directions in a 2048-dimensional feature space. The residual can vanish even with errors outside this span. It measures a projected discrepancy. It has no calibration as a probability that an update is incorrect.

## Objective for one learning step

Set \(r_i=\|x_i\|_2\|m_i\|_2\), \(\tau=(N^{-1}\sum_i r_i^3)^{1/3}\), and \(Z_i=\|R_i\|^2+\|T_i\|^2\). Freeze these values for one alternating update. Use zero for the normalized mismatch if both terms vanish.

\[
J(p,B')=\frac12\sum_i
 \left[r_i^2(1/p_i-1)+\tau^2p_i
 \left(1+\frac{\|d_iB'X_c^\top-T_i\|^2}{Z_i}\right)\right].
\]

The first term is the variance of an importance-weighted rank-one proxy with norm \(r_i\) under independent draws. The second term charges a normalized cost for participation plus an equal-weight penalty for projected mismatch. These are modeling choices. The objective does not measure exact joules or full-network gradient error. The inherited third-power mean sets the price, with no additional budget controller. Conditional on \(B'=B\), minimizing separately over \(p_i\) gives

\[
u_i=\|R_i\|^2/Z_i,\quad
p_i=\min\left(1,\frac{r_i}{\tau\sqrt{1+u_i}}\right).
\]

Use zero probability for a zero score. For nonzero scores the sampler applies the original single inverse-probability correction. Positive-probability messages are preserved in expectation at this boundary. Batch normalization and sampling can couple downstream estimates. No claim of network-wide unbiasedness follows.

## Feedback update

With \(p\) fixed, let \(Q=\mathrm{diag}(p_i/Z_i)\) with zero entries when \(Z_i=0\). Remove the common factor \(\tau^2\) from the least-squares subproblem. Use

\[
G=D^\top Q R X_c,\quad
L=\|Q^{1/2}D\|_F^2\|X_c\|_F^2,\quad
\bar B=B-G/L .
\]

Use no correction if \(L=0\). This is one normalized gradient step on the projected residual. The gradient Lipschitz constant is bounded above by \(L\) from the product of the squared matrix operator norms. Since \(W\) makes the centered residual zero, the update cannot increase the Frobenius distance to \(W\) in exact arithmetic with the probe tensors frozen. Indeed \(\langle G,B-W\rangle=\|Q^{1/2}R\|_F^2\) and \(\|G\|_F^2\le L\|Q^{1/2}R\|_F^2\).

The unmodified KP optimizer then applies the same displacement to \(W\) and \(\bar B\), with equal decay. The messages in the current step were computed before this correction. The new feedback state affects later batches. On the remaining six feedback matrices the original KP discrepancy identity still holds.

## Tests and interpretation

- Analytical checks cover the probability solution, the gradient against autograd, the step-size bound, matched feedback and zero input.
- CUDA tests check sampled indices, feedback updates and scaled messages, including the 8-example tail. The first numerical logits and classifier gradients agree with H3 on the same batch. All model gradients were checked for finiteness.
- Each saved training log records the mean projected discrepancy, mean probability, original H3 probability on the same signals, and fraction of changed decisions using identical uniforms. This isolates the immediate participation effect. It cannot reconstruct a separate H3 trajectory.
- The diagnostic compares the first classifier feedback discrepancy to the original KP decay prediction. A faster decline in this metric does not imply better classification.
- The joint variant adds two cross-batch products and a feedback correction. The estimates charge these products. The measured training time and GPU board energy include the instrumentation. The setup, validation and test evaluations are excluded.

