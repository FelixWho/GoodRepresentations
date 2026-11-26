# Interaction order and missing labeled combinations: implementation protocol

Status: proposed protocol, 22 November 2026. No neural experiment in this file
has been run. The existing frozen-head grouping campaign is complete and is
not repeated here.

## 1. Separate the two questions

**Primary mechanism question:** on a learned, identified primitive base, does
the higher-order content of the entire exposed feature span predict and control
the error increase on unseen labeled combinations?

**Secondary learning question:** can an unlabeled learned interaction head
improve the prediction/transfer tradeoff over a strong fixed-feature method at
the same output width and readout budget?

The exact parity benchmark can answer the first question. It does not by itself
establish the second: a complete fixed order-two feature class already solves
the ideal example. Do not turn success against an unconstrained head into a
claim that learning beats fixed features.

The chosen order is an inductive assumption about a task family. Source labels
cannot discover whether an order-two target or its order-three alias is the
intended extension when those targets agree on every source input.

## 2. A necessary change from the completed experiment

The completed interaction campaign used four recovered coordinates and six
pair products. The positive theorem for pairwise squared-error transfer needs
`d > 2k`, hence **at least five factors when k=2**.

Use `d=5` for the positive experiment. The old four-coordinate checkpoints
cannot be repurposed for that claim, and an oracle fifth coordinate must not be
appended. They may be used for an explicitly named negative boundary control.
New five-factor encoders are needed for the learned-base stage. Preserve the
existing renderer family, architecture conventions, paired-view mechanism and
training budget where dimension extension is meaningful; copy the actual
resolved configuration into the new manifest rather than inventing its values.

If the current renderer is hard-coded to four factors, implement and document
its five-factor generalization before starting learned-base jobs. One fixed
renderer across seeds means one observation world, not twenty worlds.

## 3. Data, splits, and permitted information

Let `mu=N(0,I_5)` and `chi(z)=product_i sign(z_i)`.

- Encoder pretraining, unsupervised recovery, head fitting, reference
  normalization, order-penalty estimation and head selection use **full-product
  unlabeled inputs**. The learner never receives `z`, parity, target functions
  or downstream labels at those stages.
- Downstream training and validation labels come only from
  `P+=mu(. | chi=+1)`.
- Downstream source-test and target-test sets are independent samples from
  `P+` and `P-`, respectively. Never tune on the latter.
- Generate every data split independently with recorded namespaced seeds and
  fingerprints. Do not create a test example by modifying a training example.
- The simulator/evaluator may use true factors to define the split, generate
  downstream labels, and compute diagnostics **after the base and head have
  been saved and hashed**. Those quantities cannot select the representation,
  recovery method, order, head weight, width or epoch.

This is generalization to combinations absent from **labeled downstream
training**, not combinations absent from pretraining. A strict pretraining
holdout is a different experiment and has no current Gaussian-base guarantee.

### Separate random-number streams

Record distinct streams for renderer initialization, encoder training,
unlabeled head fit, unlabeled head validation, reference draws, downstream
training labels, downstream validation labels, source test, target test, and
label noise. Reuse the same downstream draws across compared methods.

Use a new namespace such as `order_front_v1/smoke/i` and
`order_front_v1/confirm/i`, converted to integers by a documented SHA-256
procedure. Do not assume that an earlier experiment's seed IDs identify new
independent runs. The smoke and confirm namespaces must be disjoint.

## 4. Stages and compute gates

### Stage 0 — CPU-only mechanism and implementation checks

No encoder training. Use exact factors, an unknown orthogonal rotation, and the
published Gaussian-preserving nonlinear coordinate-warp control.

Required checks:

1. Reproduce the five-factor sign witness: maximum-order 1/2/3 minimum-norm
   risks `(source,target)=(1,1),(0,0),(0,1)`.
2. Repeat with `d=4,k=2`: complementary pairs alias. This is the sharp negative
   boundary, not a positive pairwise-generalization result.
3. Evaluate both intended pair target and complementary triple target using
   the **same source labels and noise**. Their source values coincide; a rule
   chosen to favor the pair cannot also be justified for the triple extension.
4. Verify the Sobol contrast matrix on known finite product dictionaries and
   check its normalization against exact ANOVA coefficients.
5. Run the ReLU mixed-derivative counterexample and the smooth Gaussian
   coordinate warp. The former defeats ordinary higher-derivative penalties;
   the latter defeats world-order claims from Gaussianity alone.
6. Run the retained-base cancellation control in Section 5. A head-only
   penalty must fail it; the entire-feature-space diagnostic must detect it.
7. Rotate train and test codes and verify equality of predictions from a
   properly normalized polynomial kernel ridge control to numerical tolerance.

Abort the implementation pipeline if these mathematical controls fail. Resolve
the convention/normalization error before interpreting a neural run. Do not
expand the experiment to compensate for a failed control.

**Optional controlled-base stress:** after fixing an exact-factor head and its
normalization, feed it (a) deterministic orthogonal mixtures `U_a=exp(aK)Z`
with one declared skew-symmetric K of operator norm one, and (b) a
Gaussian-preserving conditional rotation of `(Z2,Z3)` by angle
`2*pi*a*Phi(Z1)`, keeping the other coordinates. Use declared strengths
`a in {0,0.1,0.3,0.6}`. These are artificial evaluation controls, not learned
encoders or alternative factor information supplied to the method. Fix K in
the manifest, for example upper entries `K_ij=1/(1+j-i)`, lower entries their
negatives, followed by operator-norm normalization.

Both transformations preserve the full Gaussian marginal and all information.
Measure the change in true-factor leakage, source/target risk and primitive
error, while learned-coordinate reference leakage stays tied to the same
fixed head. Downstream source readers may be refitted using only source labels;
head weights, lambda, normalization and the transform strengths are not selected
using these results. This isolates why base fidelity matters and does not
promise an order penalty can repair arbitrary input-coordinate warps. It can
run on CPU with fixed feature maps before any neural experiment.

### Stage 1 — fixed-feature heads on fresh learned bases

First run three smoke seeds. Use two frozen base conditions per seed: the JEPA
base and the same base with label-free primitive recovery, or an implemented
DSReg base if it is actually available. Do not relabel the project's recovery
adapter as DSReg. Every head within a condition gets identical base checkpoints
and unlabeled data. Base comparison is secondary to the within-base order test.

For a confirmatory run use twenty fresh encoder/data seeds after the smoke
configuration is frozen. Use the actual five-factor checkpoint manifest; fail
clearly on a four-dimensional checkpoint. No oracle factor rotation may be
applied to method inputs. Evaluation-only aligned factors can be reported as
an upper diagnostic, clearly named as such.

This stage establishes the mechanism with a strong fixed-feature method. It
does not claim neural basis learning. Only proceed to Stage 2 if the recovered
base retains enough relevant factors to fit the primary task family and the
measured leakage/order distinction is active. A pilot that is uniformly poor
on both source and target is a recovery/coverage problem, not a transfer test.

### Stage 2 — learned basis/head, conditional on Stage 1

Compare a learned head with and without the proposed entire-span order
regularizer to the exact spectral fixed-feature baseline below, at identical
head width and downstream readout budget. Freeze the base. Use the following
newly declared pilot defaults, then freeze any smoke-test changes before the
confirmatory run. They are not values read from the earlier repository.

**Architecture:** a pointwise MLP `5 -> 64 -> 64 -> m`, tanh after each hidden
layer and a linear final layer. No dropout, batch normalization or other
batch-dependent forward map. Initialize weights with Xavier uniform (gain 1)
and **all biases independently from N(0,0.1^2)**, using the recorded head seed.
Zero biases would make this tanh network odd, which cannot represent the even
pair targets under a symmetric product law. Retain `R(u)=[u,h_theta(u)]`.

**Whole-frame normalization:** on independent reference draws `G~N(0,I_5)`,
compute `a=mean R(G)`, `Sigma=mean[(R(G)-a)(R(G)-a)^T]`, and the unjittered
Cholesky factor `Sigma=L L^T`. Write `F(u)=L^(-1)(R(u)-a)`; for row-major code
this means right-multiplication by `L^(-T)`. This ordering first exposes the
base and then removes its linear redundancy from the head. It is the full
representation F, with `p=d+m` coordinates, that the downstream reader gets.

**Training objective:**

```
loss = mean ||F(U_a)-F(U_b)||^2 / p
     + lambda * lambda_max(L^(-1) Q_2 L^(-T))
     + beta * (tr(Sigma)-logdet(Sigma)-p) / p,
beta = 0.01.
```

The first term has an identity predictor on the complete whitened frame.
Compute `Q_2` from contrasts of the same raw entire R, not a separately
normalized head. The covariance barrier selects a nondegenerate scale/frame;
it does not by itself impose an order bound or identify the input axes.
The order term is invariant to an invertible change of exposed output basis at
population level. This is a nonlinear learned-head objective; it is not the
spectral trace-penalty baseline's objective.

**Gradients:** backpropagate through reference centering, covariance, Cholesky,
triangular solves, the largest eigenvalue, and the covariance barrier. Do not
detach whitening: that would optimize a different surrogate. Compute the
covariance, contrast matrices, Cholesky, log determinant and eigensolver in
float64; pointwise MLP forward operations may be float32 and cast before these
matrix operations. Symmetrize the matrices to remove roundoff asymmetry. Use
`logdet(Sigma)=2*sum(log(diag(L)))` after a successful Cholesky. Do not substitute
an inverse with diagonal jitter. Degenerate largest eigenvalues admit
subgradients; log numerical failures rather than interpreting eigengradient
instability as a scientific finding.

**Optimization:** Adam, learning rate `1e-3`, no weight decay, 5,000 updates,
paired minibatch 1,024, independent reference minibatch 1,024. For each update,
use 512 independent pairs `(G,G')` and two independently uniformly sampled
coordinate triples. Each triple needs eight head evaluations; multiply the
mean outer product of its contrast by `binomial(5,3)/8`, averaging the two
triples. All reference/contrast draws are independent of the paired minibatch
and of downstream data. The first five contrast coordinates are theoretically
zero; retain them in the calculation so normalization conventions are checked.

Evaluate checkpoints every 250 steps on fixed independent unlabeled validation
data, using all ten coordinate triples and the full reference sample budget.
The same validation draws are shared across methods. Select epoch and lambda
only by the feasibility/validation rule in Section 7. Recompute and save final
normalization from the independent reference calibration sample after choosing
the checkpoint. Re-evaluate its eligibility with this saved map, then freeze
and hash the checkpoint and map before downstream labels are opened.

**Numerical failure rule:** every matrix must be finite and covariance must be
positive definite on the declared representation. Record its minimum
eigenvalue and relative eigenvalue `lambda_min(Sigma)/(tr(Sigma)/p)`. Use
`1e-8` as the pilot numerical-failure threshold, not as a theorem constant.
On a failed minibatch, perform no optimizer step and log the event. More than
five consecutive failures, more than 50 total failed attempts (1% of the
planned 5,000 updates), or a failed final
validation covariance makes that candidate ineligible. No jitter, silent
coordinate dropping, or replacement by an oracle code is permitted. A changed
initialization or explicit reduced-rank architecture is a new named candidate,
not an invisible repair. The five-step limit is a numerical triage rule; it is
not evidence about optimized objectives.

Report the product of weight-matrix spectral norms as a conservative raw-head
Lipschitz estimate, together with the full whitening operator norm. No global
regularity theorem is claimed merely because tanh activations were used.

A learned-basis claim requires improvement over the fixed-feature baseline,
not merely over a bare linear readout of primitives. If the fixed baseline is
competitive, preserve that result: it identifies an inexpensive method and
narrows the need for learned interactions.

**Function-class qualification:** the generic MLP may spend its head capacity
on nonlinear functions of individual coordinates. The interaction-only
polynomial bank excludes such functions by construction. They are therefore
not identical candidate classes, even at matched output width. Include the
370-feature spectral control below, which permits analogous univariate
allocation. If the MLP fits the intended pair tasks poorly because it allocated
capacity to univariate functions, report that coverage/allocation failure. It
does not refute the transfer theorem, which also requires useful source fit.

### Stage 3 — optional latent adaptation in a fixed coordinate frame

Only after Stage 2 is informative, train an adapter on the frozen identified
code `U0=g0(x)`, for example
`F_theta(U0)=U0+(tau/sqrt(d))*tanh(r_theta(U0))`, and expose the declared vector
`R_theta(U0)=[F_theta(U0),h_theta(F_theta(U0))]`. This gives adapter drift at most
`tau`, before any subsequent transform. Use `tau=0` as the frozen control.

All contrasts must replace coordinates in **the fixed U0 input frame**, then
recompute the entire adapter and head. Applying contrasts only after F would
allow F to relabel interactions as primitives. Include the complete exposed R
in covariance normalization and leakage. Do not change its width by retaining
additional copies of U0 without reporting that capacity change.

Call this latent adaptation, not cold-start identification or full-backbone
joint training. The teacher's factor error remains a prerequisite. Any
normalization after the residual must be included when measuring actual drift
and regularity. Updating the original image/input encoder would additionally
need a teacher-anchor argument and a way to evaluate counterfactual full maps;
that extension is deferred. Finite Gaussianity diagnostics alone do not
establish the required assumptions.

## 5. Normalize and penalize the complete exposed feature space

The downstream representation is `R=[U,h(U)]`, including every retained base
coordinate and every extra feature available to the reader. Under the declared
reference law, center it and define

```
Sigma = E[R R^T]
Q_k   = 2^(-(k+1)) sum_{|S|=k+1} E[Delta_S R Delta_S R^T]
eta_k = lambda_max(Sigma^(-1/2) Q_k Sigma^(-1/2))
```

Use the exact supported subspace if dependencies are exact. Report dimension,
rank, minimum supported covariance eigenvalue, condition number, the reference
law, and whether these are exact or estimated quantities.

**Do not add covariance jitter and report the resulting number as a
certificate.** Shrinking a feature against a fixed jitter can make that score
artificially small. A predefined rank truncation is permissible only as an
explicit change to the feature representation: save the truncation map, report
the reduced width and evaluate that exact truncated representation everywhere.
Fit no normalization or truncation on downstream test inputs.

An equivalent implementation residualizes the head against the retained base
and then whitens the complete resulting feature frame. The residual variance
must be included; head whitening before base residualization is insufficient.

### Mandatory cancellation witness

Let `a` be a unit-variance allowed-order feature and `b` an orthogonal
forbidden-order feature. Expose
`R=[a,sqrt(1-eps)*a+sqrt(eps)*b]`. The second feature is unit variance and has
forbidden energy `eps`, but the full span contains `b` exactly for every
positive eps. Entire-span generalized leakage is one (or greater under the
weighted contrast convention), not eps. Test eps in `{1e-1,1e-3,1e-6}` with
rank/conditioning reported. Arbitrary output scaling must not change eta.

### Reference versus world-factor order

For an exactly Gaussian identified base, independent standard-Gaussian draws
are the reference. On a learned approximate base, the penalty is a statement
about functions of those learned coordinates under that declared reference.
Also report actual full-data covariance and dependence diagnostics. Do not
equate learned-coordinate leakage with world-factor leakage without a base
error/regularity argument.

After freezing each method, a simulator-only evaluator may estimate the
true-factor ANOVA contrast of `R(g(render(z)))`. It must not feed this diagnostic
back into representation fitting or selection. This distinguishes an order
penalty that works in its own coordinates from a meaningful world-order effect.

## 6. Strong fixed-feature baseline and exact optimizer

Use normalized one-dimensional Hermite functions of degrees 1,2,3 and all their
products on distinct coordinate subsets. Keep factor support size and degree
separate in the code metadata.

- Full maximum-order-two dictionary, including intercept and univariates:
  `1+5*3+10*9=106` features.
- Full maximum-order-three dictionary: `106+10*27=376` features.
- For a separate interaction-only appended head, use supports of size 2 or 3:
  90 pair functions plus 270 triple functions. Retain the five base coordinates
  separately. This explicitly excludes univariate filler; it is a declared
  modeling restriction, not something an order-two ceiling accomplishes.
- **Univariate-permitting spectral control:** append the ten univariate
  functions `h_2(u_i),h_3(u_i)`, i=1,...,5, to those 360 interaction candidates,
  giving a 370-feature bank. Their order-two penalty weights are zero.
  Exclude degree-one univariates because those five coordinates are already
  retained in the base. Use the same output m, exact solver, lambda path and
  selection rule. This control matches the MLP's permission to allocate head
  capacity to univariate functions, although a finite polynomial bank and an
  unrestricted tanh MLP still differ in within-factor expressivity.

Use the interaction-only bank for matched-width head comparisons, with primary
extra width `m=30` (three channels per pair are possible) and secondary width
`m=10`. The full 90-feature pair expansion is a larger-capacity reference,
not a fair 30-feature competitor. The maximum-order-one underfit control belongs
to Stage 0; do not attempt to force a whitened 30-dimensional order-one head
into an interaction-only dictionary.

For `H=A Phi`, `AA^T=I_m` under the analytic Gaussian reference. Let `W_k` be
diagonal with entry `binomial(support_size,k+1)` for each feature. Then the
trace contrast penalty is exactly `tr(A W_k A^T)`. With the identity predictor,
empirical paired squared alignment plus this trace penalty is

```
tr[A (S_a + S_b - C - C^T + lambda*W_k) A^T],
S_a=E[Phi(U_a)Phi(U_a)^T], S_b=E[Phi(U_b)Phi(U_b)^T],
C=E[Phi(U_a)Phi(U_b)^T].
```

The bottom `m` eigenvectors give a global optimum. The shortcut of taking top
eigenvectors of `sym(C)-lambda*W_k/2` is valid only when within-view covariances
are identity, or when explicitly optimizing that different normalized score.
On imperfect learned bases, retain `S_a+S_b`. Centering conventions must be
fixed before fitting, and any covariance/coordinate transforms must be
propagated into the penalty matrix.

The spectral trace penalty is a solved baseline. The method's final
entire-space generalized leakage must still be computed and reported. A
trace penalty and an operator-norm penalty are different objectives; do not
substitute one while claiming to optimize the other.

Mandatory fixed controls:

1. Same dictionary, same m, no order penalty.
2. Same dictionary, same m, selected trace penalty.
3. Same m, hard exclusion of triple features before spectral fitting.
4. Full fixed pair expansion, disclosed higher dimension.
5. A fixed balanced or seeded random projection of the pair dictionary,
   same m, no paired-data learning. Record its actual measured coverage.
6. The univariate-permitting 370-feature spectral bank, with and without order
   control, at the same m. Keep the strong interaction-only and hard-pair
   baselines; do not replace them with this potentially weaker allocation rule.

### Strong fixed smooth controls

Do not make tanh MLP versus degree-three Hermite features the only learned/fixed
comparison. That could be a selected basis mismatch. Add:

1. **All ten normalized tanh(2u_i)tanh(2u_j) pair features.** This is an explicit
   target-family-matched reference in the ideal identified frame, requiring
   only ten extra dimensions. State that its shape matches the declared smooth
   family; do not describe it as an agnostic unsupervised discovery. A learned
   method need not beat this complete known low-order basis on exact factors.
2. **A richer fixed bounded bank with slopes `{0.5,1,2,4}`.** For each slope a,
   include `tanh(a*u)` and its centered square
   `tanh(a*u)^2-E_gamma[tanh(a*G)^2]`. Orthogonalize these eight univariate
   functions under the standard Gaussian reference, separately within odd and
   even parity blocks, using high-accuracy one-dimensional quadrature. Apply
   this same fixed transform to every coordinate. This preserves factor order.
   Products on all ten coordinate pairs give 640 fixed pair functions. Compress
   them to the same m using the exact paired-alignment spectral solver and
   compare to a seeded fixed projection at that m. The bank contains the
   target-matched tanh2 functions in its span and provides even functions for
   the secondary mixed-parity task family. Report its feature-construction
   cost and basis-Gram conditioning.

If the univariate Gram is numerically singular, remove only analytically exact
dependencies or use an explicitly recorded reduced bank with its actual rank;
do not make a jittered inverse an orthonormality claim. No target labels enter
the compression. The raw Hermite and bounded banks answer distinct controls;
neither may be selected after seeing target-test performance.

The primary claim remains robustness and transfer with useful source fit. A
complete known low-order basis can already be optimal in the ideal problem;
learning is only needed if it improves a stated resource/robustness tradeoff.

The complete total-degree polynomial kernel is an invariance check on a small
common dataset; it need not be run as a huge extra benchmark at every budget.
It is not equivalent to the per-coordinate-degree dictionary above.

## 7. Hyperparameter selection without hidden target information

Use lambda grid `{0,0.01,0.1,1,10,100}` plus the hard-order endpoint. Fix `k=2`
for the declared order-two task hypothesis; evaluate `k=3` as the unrestricted
contrast. Do not use true latent targets to select k.

For each lambda, fit with the same unlabeled pairs and select only using
independent full-product unlabeled validation inputs:

1. Estimate entire-space eta under the declared reference.
2. Retain candidates meeting a prespecified leakage target, initially
   `eta<=0.05`, with covariance rank/conditioning valid. This is an empirical
   selection criterion, not a certified population bound unless estimation
   uncertainty has also been proved/controlled.
3. Among retained candidates, minimize validation paired prediction/alignment
   loss under the same predictor access; break ties toward the larger penalty.
4. If none passes, report failure and use the hard-order method as a separately
   named baseline. Do not lower the threshold after inspecting target errors.

Always report the whole prespecified lambda path; the selected method remains
the primary comparison. Epoch selection and architecture choices also use only
unlabeled criteria. The source-label validation below chooses only the
downstream reader after representations are frozen.

For the separately named **unregularized control**, choose its checkpoint by
minimum unlabeled prediction/alignment loss subject to covariance validity,
without imposing the order threshold. Otherwise an order-violating control
would disappear from the comparison. It remains ineligible to be called the
selected order-controlled method. If final independent normalization changes a
selected method's leakage beyond the threshold, report the failed eligibility
check and the hard-order baseline; do not relax the threshold or use target
labels to choose a replacement.

Suggested finite-data budgets per base: 32,768 unlabeled paired fit examples;
8,192 independent paired validation examples; 32,768 independent reference
examples; 32,768 source-test and 32,768 target-test examples. Use exact reference
covariance/contrast formulas for finite dictionaries where available, and record
which numbers are analytic. These are new protocol choices, not claims about
the earlier repository configuration. Smoke checks may reveal infeasible
moment variance; changes must be frozen before confirmatory runs.

## 8. Downstream tasks and readouts

The simulator standardizes each noiseless target to mean zero and variance
one under full mu. The learner receives only labels on P+.

Primary smooth task family: all ten unordered pairs
`t_ij(z)=tanh(2*z_i)*tanh(2*z_j) / E[tanh(2*G)^2]`.
Each has factor order two, bounded derivatives, and within-factor complexity
beyond a raw product. Target shape is evaluator configuration, not a feature
fed to fitting. Its parameter is fixed in advance, not tuned for a favorable
result.

Secondary families:

- All ten raw products `z_i*z_j`: checks whether gains are just appending
  ordinary products.
- All twenty directed polynomial products `h_3(z_i)*h_2(z_j)`, i!=j:
  order two but total degree five. These are represented by the full fixed
  degree-per-factor-three pair bank; that baseline is deliberately strong.
- All ten sign products and their complementary three-sign products:
  exact-alias diagnostic, not the primary smooth target.

Add independent Gaussian label noise of variance 0.1. Fit on nested label
budgets `{32,128,512}`, with an equally sized independently drawn source-label
validation set. Primary endpoint uses 128 training plus 128 validation labels;
the complete prespecified curve is secondary. Use five common noise
repetitions per seed, averaging tasks and repetitions **before** seed inference.

Fit a dense affine reader with a declared coefficient norm bound, initially
`W=2`, in the full reference-whitened exposed feature frame. Use deterministic
capped ridge / trust-region least squares, with ridge grid
`{0,1e-4,1e-3,1e-2,1e-1,1,10}` selected on source validation. The intercept is
unpenalized; report the actual coefficient norm and any active constraint.
Ridge strength uses mean squared loss, not unnormalized sum loss.

Any changed reference whitening changes the coefficient metric and must be
recorded. Do not compare constrained weights in incomparable feature scales.
Do not allow a nonlinear downstream predictor to silently reconstruct the
excluded interactions; that is a separately named reader-capacity control.

## 9. Endpoints, uncertainty, and interpretation

For every target, report source-test MSE, target-test MSE, their difference,
their square-root difference, readout norm, eta, trace contrast energy, head
and full-frame covariance spectra, effective width, and training/selection cost.
For learned bases also report evaluation-only primitive fidelity and
world-factor leakage. Keep raw per-seed per-task values.

Primary Stage-1 comparison: selected order control versus no penalty, same
base/dictionary/width. Primary Stage-2 comparison: learned regularized head
versus the strong selected fixed-feature baseline, matched width/readout.
Use paired seed-level differences and 95% intervals; adjust the two declared
comparisons if testing both as one confirmatory family. Do not count targets,
noise repetitions, or reference draws as independent encoder seeds.

Interpret a benefit as transfer-specific only with source fit accounted for.
Report source noninferiority with a prespecified normalized-MSE margin 0.02,
as well as absolute target improvement. A point improvement below 0.02 may be
statistically detectable yet practically small. Report per-pair coverage,
worst-pair error and all target families; success on a few selected pairs is
not broad compositionality.

### Results that stop or narrow the claim

- Mathematical control fails: stop and repair implementation.
- Small head-only penalty but large entire-space eta: cancellation/scale bypass,
  not useful order control.
- Small learned-coordinate eta but large world-factor eta: base identification
  is inadequate for a world-order claim.
- Source and target both poor: insufficient task coverage/approximation; a small
  transfer gap is not success.
- MLP or univariate-permitting spectral head fills with single-factor functions:
  order control did not ensure interaction coverage. Poor source fit in this
  case is an allocation failure, not a counterexample to the transfer bound.
- Hard fixed order-two features solve the problem as well as the learned head:
  mechanism supported, learned-basis advantage unsupported.
- Improvement comes only from larger output width or more labels: capacity
  improvement, not the proposed structural effect.
- Only the sign witness improves: exact alias control works; smooth-target
  usefulness remains unestablished.
- Pair target improves and complementary triple worsens: expected inductive
  bias, not discovery of the intended target from identical source data.
- d=4 pairwise control fails but d=5 succeeds: expected threshold behavior.

## 10. Artifacts the experimental agent must return

Return the resolved config and immutable checkpoint/data/head fingerprints;
software versions and deviations; Stage-0 check outputs; raw per-seed
per-task/per-budget metrics; selected lambdas and unlabeled selection values;
covariance/contrast matrices and their spectra; fitted normalization maps and
readout norms; a concise summary distinguishing primary, secondary and
diagnostic results. Identify anything not run. No prose-only result table
without the arrays needed to reproduce paired uncertainty.

The accompanying config template leaves renderer and checkpoint paths unset
because those must be read from the actual repository. A runner must refuse a
learned-base launch until those fields and dimension checks are resolved; it
must not silently fall back to oracle factors.
