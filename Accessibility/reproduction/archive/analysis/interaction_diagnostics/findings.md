# D. What can a label-free structural diagnostic certify?

## Scope

This is a diagnostic for a frozen representation, not an encoder regularizer.
It measures a specified part of the observed conditional mean. It does not
identify semantic factors without structural assumptions, or certify every
order of compositionality. A learnable encoder could make a fixed-order moment
vanish while retaining interactions at a higher order, so minimizing this score
alone is not an acceptable proposal.

Let U be a standard Gaussian d-vector and t a scalar observation with the
required finite mixed moments. The population tensor

\[
T_k=\mathbb E[t\mathcal H_k(U)]
\]

is symmetric. Its k-th Gaussian-chaos component in the conditional mean of t is
\(m_k(U)=\langle T_k,\mathcal H_k(U)\rangle/k!\).
The isometry is \(\mathbb E[m_k(U)^2]=\|T_k\|_F^2/k!\).

## Third-order residual bounds actual mixed-cubic energy

Fix an orthogonal basis R, fitted on independent training data if necessary,
and express all three tensor slots in that basis, obtaining S. Define

\[
E_3(R)=\frac{\|S\|_F^2-\sum_i S_{iii}^2}{6}.
\]

This is the squared L2 norm of the mixed cubic terms in those coordinates.
For v standard Gaussian, let M_v be T_3 contracted in its last slot and set

\[
D_3(R)=\mathbb E_v\|\operatorname{offdiag}(R^\top M_vR)\|_F^2.
\]

Then

\[
\boxed{D_3(R)/6\le E_3(R)\le D_3(R)/4.}
\]

Proof: rotational invariance of v gives D_3=sum_(i != j,k) S_ijk^2.
For a symmetric coefficient with two equal indices, two of its three ordered
placements have unequal first two indices. With three distinct indices, every
placement does. Thus D_3 lies between two thirds and all of the total mixed
tensor energy; divide that energy by 3! to obtain the bounds.

This statement does not assume U=QZ or an additive observation mechanism.
Its interpretation is restricted to the cubic component of E[t|U].

## General order

For order k, contract the remaining k-2 slots using independent Gaussian
vectors, rather than repeatedly using one vector. Define D_k as the expected
squared off-diagonal Frobenius norm of the resulting matrix. Let E_k be the
mixed k-th chaos energy, excluding pure univariate terms. Then

\[
\frac{D_k}{k!}\le E_k\le\frac{D_k}{2(k-1)!}.
\]

For an index multiplicity pattern n_1,...,n_d with sum k, the fraction of
ordered entries whose first two indices differ is
\((k^2-\sum_i n_i^2)/(k(k-1))\). For any mixed pattern this fraction is between
2/k and 1. This proves the bound. For k=2 the two endpoints coincide.

## An unbiased held-out estimate

Fit R on a training set. On two independent evaluation blocks A and B estimate
the same contraction matrices. Conditional on R and the contraction vectors,

\[
\mathbb E\langle\operatorname{offdiag}(R^\top\widehat M_v^AR),
\operatorname{offdiag}(R^\top\widehat M_v^BR)\rangle
=\|\operatorname{offdiag}(R^\top M_vR)\|_F^2.
\]

This removes the positive sampling-noise bias of a squared empirical residual.
Freeze or independently fit every preprocessing operation and residual control.
Use unbiased sample-mean moment estimates: a median-of-means estimate is not
generally unbiased and cannot be substituted into this identity without a
separate argument.
One can sum over all coordinate contractions or average independent random
contractions. An individual estimate can be negative; this is not negative
interaction energy. Uncertainty must be reported. The construction is a
standard independent-product/U-statistic idea, not a claim to invent it.

## A precise finite-order blind spot

Let

\[
t(U)=\sum_i\lambda_i H_3(U_i)/6+\gamma U_1U_2
 +\epsilon H_2(U_1)H_2(U_2)/2.
\]

The quartic product has variance epsilon squared and is orthogonal to every
cubic moment. In the identity basis D_3=E_3=0 for any epsilon, while
E_4=epsilon squared and D_4=16 epsilon squared. Thus passing a cubic diagnostic
does not certify an additive-plus-quadratic model. This example leaves the
nonzero cubic axis information intact; it challenges broad model validation,
not the conditional axis theorem itself.

The reproduction uses ten-point product Gaussian quadrature in d=3 to verify
the identities. It then uses 300 repetitions, two independent blocks of 4,000
samples, and seed 261121. For an additive-plus-quadratic null, the independent
product estimate averages -0.000248 (Monte Carlo SE 0.000861); the one-block
squared estimate averages 0.040516. With quartic amplitude 2, the true cubic
score is still zero: the corresponding averages are 0.006486 (SE 0.030682)
versus 0.877036. These are estimator checks, not trained-JEPA evidence.

## Relation to known algebra

For a real symmetric third-order tensor, simultaneous diagonalizability of all
matrix contractions is equivalent to an orthogonal tensor decomposition.
Pairwise commutation is an equivalent population test because the contraction
matrices are real symmetric. In a common diagonalizing basis, tensor symmetry
forces every off-pure-diagonal entry to vanish. These algebraic conditions
belong to established orthogonal tensor decomposition literature; see Robeva,
*Orthogonal Decomposition of Symmetric Tensors* (2016),
https://arxiv.org/abs/1409.6685, and Boralevi et al., *Orthogonal and unitary
tensor decomposition from an algebraic perspective* (2017).

The worthwhile research role is an honest validation layer for the proposed
recovery pipeline, with an explicit order of validity and a noise correction.
It is not a universal compositionality metric.
