# What remains identifiable after removing the engineered anchor?

The noiseless remaining observations are

X = f(f(ZA)B)C,

with A, B, C orthogonal and f(u)=(u+0.2u³)/sqrt(2.8).
Every scalar derivative is positive and f maps R onto R. Thus this observation
map is a smooth bijection with a smooth inverse. Removing the extra anchor does
not remove any latent information. The numerical inverse test checks this at
machine precision; the inverse is never available to the fitted methods.

There is also a stronger *model-class* identifiability statement. Suppose both
views share a smooth invertible observation map, the view-specific latent vectors
have standard Gaussian marginals, and their joint distribution is Gaussian with
positive, distinct diagonal cross correlations rho=(0.9,0.7,0.4,0.15). Within this
class, the factors are identifiable from the paired distribution up to signed
permutation, even if the diagonal correlations are not known beforehand.

To see this, let g be a second smooth invertible latent parametrization, shared
by the views, giving another standard-marginal Gaussian channel with nonzero
diagonal correlations rho'. For the original joint density, the mixed derivative
of its log density is the constant invertible matrix

K = diag(rho_i/(1-rho_i²)).

Under the change of variables g, the log-Jacobian terms depend on only one view
and disappear from the mixed derivative. The Gaussian density in the new
coordinates therefore gives, for all z0,z1,

K = Dg(z0)^T K' Dg(z1).

Fixing z1 makes the rightmost two matrices constant and invertible, forcing
Dg(z0) to be constant. Hence g is affine. Standard Gaussian marginals force its
translation to zero and its linear part to be orthogonal. An orthogonal matrix
that turns a diagonal covariance with distinct eigenvalues into another diagonal
covariance can only permute its eigenvectors and change their signs. This proves
the stated ambiguity class.

This argument assumes a common smooth invertible renderer, nonzero channel
correlations and the joint Gaussian channel model, not merely Gaussian marginal
regularization. It is not a proof that finite-budget JEPA learns that model, that
the trained encoder is invertible, or that linear observation anchors yield
simultaneously diagonalizable third-order tensors. Our recovery algorithm may
fail even though factors are identifiable in this model class. Positive recovery
observation noise in the stress tests is outside this noiseless claim.

The fifth-order structural controls likewise preserve information but contain
zero population H3 information in every linear observation projection. Their
null result constrains this third-order method, not all possible nonlinear
statistics or factor-recovery procedures.
