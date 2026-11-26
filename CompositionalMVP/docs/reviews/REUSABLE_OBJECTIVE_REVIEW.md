# Objectives for reusable compositions and their counterexamples

**Scope correction:** the temporal predictive-factorization results below
concern disentanglement of dynamical components. They do not establish reuse
of computations across new compositions. See the separate
[functional composition objective and checks](../history/COMPOSITION_TRANSFER_OBJECTIVE.md)
for a direct transfer criterion and its architectural requirements.

The current static reconstruction objective does not distinguish a compact
entangled code from reusable primitives. The objectives reviewed here do not
provide a validated replacement for that setting. There is, however, a stronger
conditional candidate when ordinary observation sequences are available:
information retention plus separate predictive mechanisms, optionally regularized
for sparse dependencies. An exhaustive finite-world check below shows that this
candidate can reject entanglement and select active components without factor
labels. Conditional prediction alone permits whole-state packing. Combining it
with sufficiently strict reconstruction through the original squarefree
readout excludes that packing solution in the checked world, even without
specifying the coordinate cardinalities. This is a conditional finite-world
result, not neural training or a general compositionality theorem.

## What the cited paper establishes

[Elmoznino, Jiralerspong, Bengio and Lajoie](https://arxiv.org/html/2410.14817v3)
define compositionality through expressivity relative to the complexity of
constructing a representation from discrete parts. Their score uses a
decomposition selected by minimum total description length. Its components are
not free variables for maximizing a ratio. Appendix F proposes an auxiliary
discrete autoencoder regularizer, relying on approximately unchanged semantics
as the main encoder updates. The paper does not establish that this trains an
encoder to generalize compositionally; Appendix E leaves that empirical
connection to future work.

The paper's definition does not identify compositionality with recovering the
original physical axes. This distinction matters for our counterexample:
some entangled encodings still support simple reusable computations. Rejecting
all such encodings would be a stronger goal than computational reuse.

## Exact counterexamples for the static candidates

Let \(a,b\) be independent uniform signs. The observation contains
\(x=(a,b,ab)\). Compare the codes \((a,b)\) and \((a,ab)\). Each stores two
independent bits. Their reconstruction functions are, respectively,

\[
D_1(u)=(u_1,u_2,u_1u_2),\qquad
D_2(v)=(v_1,v_1v_2,v_2).
\]

Both require two direct outputs and one cross-product. Each encoder merely
selects two observed channels. Thus encoder sparsity, reconstruction sparsity,
number of product operations, factorized code rate, and reconstruction accuracy
can all agree. A symmetric prior on quantized weights also assigns the same
cost to the signed selection matrices.

The numerical check enumerates all 24 bijections from the four observations to
two sign-valued code coordinates. Eight codes select the physical axes up to
sign and permutation; 16 include the product. Every code has two independent
bits, exact reconstruction, two nonzero encoder weights, and three nonzero
reconstruction weights. All pass encode-decode consistency for every possible
recombination. These results rule out claiming that those criteria exclude
compact entanglement.

Constant codes have best possible reconstruction MSE 1 on this target. A single
factor, a duplicated factor, or a single product has minimum MSE \(2/3\).
An accuracy constraint below that level excludes these information-losing
solutions, but not the invertible entangled codes. Finite-bit capacity addresses
unlimited-precision storage; it does not select axes.

### Direct ratio optimization is unsafe

A surrogate that increases the decomposed numerator when extra unused random
tokens are added can reward irrelevant information. That would not implement
the cited paper's definition: its total-description minimization must first
remove such waste. Even a correct implementation still does not distinguish
the equally simple sign encodings above.

## What directly optimizing transfer adds

[Alet, Lozano-Perez and Kaelbling's modular meta-learning](https://proceedings.mlr.press/v87/alet18a.html)
learns a module library across tasks. At test time its basic method freezes the
module parameters and selects a composition using a small support set. Its
training objective scores independent query examples after that selection.
The task programs and module weights are not supplied. The composition grammar
and module capacity are supplied.

An encoder extension would be

\[
p_\tau^*=arg\min_{p\in\mathcal P_{B,C}}
\mathcal L_{S_\tau}(p[E_\phi,\mathcal M_\theta]),
\qquad
\min_{\phi,\theta}\mathbb E_\tau
\mathcal L_{Q_\tau}(p_\tau^*[E_\phi,\mathcal M_\theta]).
\]

Here \(S_\tau\) and \(Q_\tau\) are support and query observations, and
\(\mathcal P_{B,C}\) limits both the finite description and execution cost of
the new program. The encoder and mechanism library stay frozen within each
task. Any new constants, task descriptions, or stored support information must
be included in the program budget. Deriving tasks from observed masks or
measurement targets would be our extension, not a demonstrated result from
that paper.

This objective directly rewards few-shot predictive transfer, whereas ordinary
compression does not measure it. It does not establish the intended encoder
decomposition. Checks expose three distinct limitations:

1. If an encoder sees a target before it is masked, copying solves the task.
   Masking must precede encoding.
2. Even then, a mask-conditioned encoder can compute a whole bank of predicted
   targets. A short task program selects a coordinate. New masks prevent a
   finite mask lookup, but not a compact universal imputer. Thus the apparent
   reuse may be entirely inside the encoder.
3. A cheap invertible recoding followed by a cheap inverse in the library can
   preserve transfer. Whether that is undesirable depends on whether the goal
   is computational reuse or identification of particular factors.

Two numerical checks confirm that meta-learning does not automatically remove
these ambiguities. For the balanced task family predicting \(a,b,ab\), all 24
sign encodings have exactly the same expected query error after one, two, or
three support examples when selecting among the six signed monomial programs.
For Gaussian inputs and linear tasks, a dense orthogonal rotation of the code
leaves ridge-adapted predictions identical at five support budgets. These are
specific symmetric task families, not a claim that transfer never favors
factorized codes.

**Decision:** modular meta-learning is a meaningful objective for operational
reuse across tasks. It has not passed the encoder-precomputation check as a
replacement for our primitive-discovery objective. A suitable independently
motivated task family and computational restrictions would still be needed.

## A conditional candidate with a positive exhaustive check

Ordinary temporal observations supply information absent from shuffled
snapshots. The relevant modeling preference is that the next state is generated
by separate mechanisms whose random innovations are independent given the
past. The coordinates themselves may interact and need not be marginally
independent. A sparse graph can restrict how many past coordinates each
mechanism reads.

[Lachapelle et al.](https://proceedings.mlr.press/v177/lachapelle22a.html)
implement this direction with a variational sequence model and graph-sparsity
regularization. Their temporal setting need not contain observed actions or
interventions. The
[extended treatment](https://arxiv.org/html/2401.04890v2)
requires a suitable observation map, sufficiently varying transitions, and
appropriate graph structure; general graphs provide only partial
disentanglement. Its experiments supply the correct latent dimension and leave
learning dimensionality to future work. Conditional independence also excludes
instantaneous causal links and correlated current innovations. These are
substantive assumptions, not consequences of unlabeled data alone.

A finite-code version of the idea is

\[
\min_{E,p,G}
\mathbb E\left[-\sum_i\log_2
p_i(z_{t+1,i}\mid z_{t,\operatorname{Pa}_G(i)})\right]
+\lambda\lVert G\rVert_0+\gamma R(z)
\quad\text{subject to}\quad
D_{\mathrm{reconstruction}}\le\varepsilon.
\]

The code alphabet and a maximum number of slots are capacity choices. Neither
slot identities nor the number of active bits need be given to this finite
optimization. The alphabet nonetheless supplies an explicit granularity prior;
it is not unrestricted discovery of variable cardinalities. Whether a neural
approximation reliably finds the preferred codes is an additional empirical
question. Shared low-arity mechanism networks or a
fixed operator library could parameterize the conditional models; the
exhaustive check below does not evaluate either neural implementation or
parameter sharing.

### The world used for the check

Consider an interacting stationary four-state process:

\[
a_{t+1}=b_t\eta_t,\qquad
b_{t+1}=a_tb_t\xi_t,
\]

where \(\eta_t\) and \(\xi_t\) independently flip signs with specified
probabilities. The stationary observation distribution is uniform over
\((a,b,ab)\), so static compression still cannot distinguish the 24 codes.
The second transition is explicitly a composition involving two distinct
variables.

The score used for the exact check is the best possible factorized conditional
negative log-likelihood, plus a small factorized code-rate term:

\[
J(E)=\sum_i H(Z_{t+1,i}\mid Z_t)
+0.01\sum_i H(Z_{t,i}).
\]

Lossless reconstruction is required. Every injective encoding of four opaque
observed states into four binary slots is enumerated: \(16\times15\times14
\times13=43{,}680\) encoders. The evaluator uses only the encoded observational
joint transition table, not factor labels. Labels defining the world are used
afterward to classify the minima. Predictors read the entire previous state;
the graph
sparsity term is **not** evaluated in this check.

| Flip probabilities | Global minimizing encoders | Active slots at every minimum | Minima containing the entangled product | Best entangled score gap |
|---|---:|---:|---:|---:|
| 0.1, 0.1 | 192 | 2 | 0 | 0.2111 bits per transition |
| 0.1, 0.5 | 384 | 2 | 192 | 0 |
| 0, 0.1 | 384 | 2 | 192 | 0 |
| 0.5, 0.5 | 576 | 2 | 384 | 0 |
| 0, 0 | 576 | 2 | 384 | 0 |

In the first case, all minima encode the original two factors up to signs,
permutations, placement in the four available slots, and constant unused slots.
The number 192 counts those equivalent placements. Neither the true count nor
the factor assignments were supplied to the optimization. This is a positive
result for the specified discrete world, not for arbitrary continuous images.

### Why the preference exists and when it disappears

In the physical coordinates, the unpredictable changes are independent. In
the code \((a,ab)\), both changes involve the same noise \(\eta\). A
factorized transition model must spend additional likelihood bits because it
cannot model that dependence. With both flip probabilities 0.1, the optimal
physical-code conditional cost is 0.9380 bits per transition, whereas the
entangled code costs 1.1491. Their snapshot rates remain identical.

This distinguishes encodings through observable transition statistics, rather
than through a claim that compactness implies meaning. It also reveals the
failure boundary. If a factor is freshly uniform at every step, if a relevant
innovation is deterministic, or if all states are iid, some or all of the
ambiguity returns. Completely deterministic dynamics give no independent-noise
signal in this example. Image augmentation noise is not evidence that the
underlying world has independent physical innovations.

There is a further exact failure when the alphabet restriction is removed.
One four-valued slot can encode the complete opaque observed state. Its
conditional prediction cost equals the joint transition entropy, and its rate
is two bits. It therefore ties the physical two-slot code in every case above.
With one variable, there is no between-variable conditional-independence
constraint. The positive result identifies active binary slots, not unrestricted
physical variable count. Reusable composition is not established merely by
obtaining those bits.

**Decision:** this is a defensible conditional preference for organizing fixed
small-alphabet slots in observational sequences when considered alone. The
packing issue requires a further constraint. This positive result does not
establish reuse of a learned module library or compositional generalization.

## Combining predictive factorization with restricted reconstruction

There is a stronger candidate that directly extends our original squarefree
reconstruction idea. Retain the predictive and factorized rate costs, and require
the teacher to be reconstructed by

\[
D_{\mathrm{cross}}(z)=c+\sum_i u_i z_i+
\sum_{i<j}v_{ij}z_i z_j.
\]

For the four-state target \(Y=(a,b,ab)\), demand exact reconstruction or mean
squared error strictly below \(1/3\), averaged over the three target coordinates.
This excludes every information-losing encoding. Merging even one pair of
states has minimum MSE \(1/3\), including when its decoder is unrestricted.
A single packed four-valued coordinate has minimum MSE \(2/3\) under the
squarefree readout: with all other coordinates constant, its feature span is
only affine in that scalar. All 24 permutations of a four-valued scalar were
checked numerically, together with every noninjective partition of the states.

This gives a short population-level argument extending the exhaustive binary
check to arbitrary finite coordinate alphabets. For every injective code,

\[
J(E)=H(X_{t+1}\mid X_t)+\gamma H(X_t)
+\operatorname{TC}(Z_{t+1}\mid Z_t)
+\gamma\operatorname{TC}(Z_t),
\]

where total correlation is the sum of coordinate entropies minus joint entropy,
and \(\gamma>0\). The physical code reaches the lower bound by making both
total-correlation terms zero. Therefore every global minimizer must have
independent marginal coordinates and independent next coordinates conditional
on the previous state.

Four equiprobable joint states with independent coordinates can have either one
four-valued nonconstant coordinate or two binary nonconstant coordinates.
Restricted reconstruction excludes the former. For flip probabilities
\((0.1,0.1)\), conditional dependence excludes the parity alternatives among
the latter. The remaining minimizers correspond to the two physical factors up
to individual relabeling, placement, and constant unused coordinates. Neither
the number of active coordinates nor their cardinalities is supplied in this
argument. The binary enumeration verifies the remaining discrete bases.

This is a positive conditional result for the **combined** objective, rather
than a claim that predictive factorization alone solves packing. It depends on
the target geometry, the restricted readout, information retention, and the
observed independent innovations. With deterministic or insufficiently varying
transitions, the parity ambiguity returns even under restricted reconstruction.
The original unit-variance requirement on every output must also change:
inactive slots need gates or an explicit inactive state; only active slots are
normalized.

The argument does not extend automatically to our arbitrary eight-dimensional
teachers. Their coordinates may not be expressible from the desired physical
variables through this readout. It also does not prove neural optimization,
compositional generalization, or sharing of learned mechanism parameters across
new tasks. It provides a reason to test the combined objective in a new
observational-sequence experiment with explicit success and failure controls.

## Recommendation for the current project

No static candidate examined has passed all the requested checks as a new
compositionality regularizer for the current shuffled-snapshot encoder.
Compression and latent cycles leave explicit counterexamples. Transfer
objectives add a useful observable criterion but can reward a bank of
precomputed predictions. Predictive mechanism factorization supplies a genuine
new distinguishing signal when the data contain appropriate temporal structure.

For static data, the next proposal should first specify what independently
observed tasks or structural assumption makes reuse beneficial. For temporal
data, the combined predictive-factorization and restricted-reconstruction
objective above merits a separate test that
includes both successful and deliberately symmetric failure worlds, excess
latent capacity, and unseen combinations. It should not be described as a
successful rerun of the original static objective.

The reproducible [counterexample script](../../check_reuse_objectives.py) and
[numerical output](../evidence/reuse_objective_checks_20261102.json) contain all
checks. No neural encoder was trained for this review.
