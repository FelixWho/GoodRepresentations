# Training for reuse of computations through frozen composition

The candidate is to minimize prediction error on new query examples after
allowing a task to select only a short composition of frozen learned mechanisms.
The encoder and mechanism library learn across tasks; their weights do not
change during support-set adaptation. This is an operational objective for
functional reuse, rather than compression or separation of latent factors.

It is a constrained learning problem, not a scalar regularizer that can be
added safely to the existing unrestricted global encoder. The constraints on
information flow are essential. Exact finite tests below demonstrate that the
objective can select genuinely reusable operations, and also expose failures
under insufficient task variation. Neural perception and raw-image latent
discovery remain untested.

## The objective

For each observational prediction problem \(\tau\), split examples into a
support set \(S_\tau\) and disjoint query set \(Q_\tau\). Learn a shared encoder
\(E_\phi\) and a small library of operations \(\mathcal M_\theta\).

\[
p_\tau=A(S_\tau;E_\phi,\mathcal M_\theta),
\qquad
\min_{\phi,\theta}\;
\mathbb E_\tau\left[
\mathcal L_{Q_\tau}\bigl(
\operatorname{Exec}(p_\tau,E_\phi,\mathcal M_\theta)
\bigr)\right].
\]

The support-only procedure \(A\) selects a discrete program from a bounded
grammar. It cannot train new per-task continuous weights or access query labels.
Its selected program is fixed across query examples and is selected before
their inputs are evaluated. Outer training changes the encoder and library to
make this procedure predict well. Evaluation freezes them and applies the same
support-only procedure to new prediction problems.

For a neural implementation, gradients through a relaxed search or a discrete
search-and-gradient procedure can update \(\phi,\theta\). The present checks
use exact search and therefore test the finite objective's solutions, not SGD.

This follows the operational idea of
[Alet et al.'s modular meta-learning](https://proceedings.mlr.press/v87/alet18a.html):
learn shared modules across tasks and select compositions with frozen weights
for new tasks. The proposed local-encoder restrictions below are an additional
condition for our encoder setting, not a result supplied by that paper.

## Information flow that closes the encoder shortcut

Each encoder invocation sees only one observed input region or record. It does
not see another input, a task identity, the requested prediction, or
sample-dependent shared state. A primitive reads at most two encoded inputs or
intermediate values, returns the same bounded representation type, and has no
task instruction channel. There is no unrestricted global prediction head.

For example, a valid prediction could have the form

\[
m_2\bigl(m_1(E(x_1),E(x_2)),E(x_3)\bigr).
\]

An individual encoder cannot precompute this joint output because it never
receives the other inputs. A controller cannot compute the query answer and
communicate it through routing: its program is chosen from the support set and
is fixed before query inputs are evaluated. Routing choices, constants, call
counts, module capacity, runtime, and interface precision must all be bounded.

The partition into observed patches or records is a substantive architectural
prior. It is not a list of underlying latent variables, and patches need not
correspond to objects. Nevertheless, it is not valid to claim that locality
solves perception or discovers a physical ontology. A global preprocessing
network would reopen the shortcut and must be counted as mechanism computation.

[Chang et al.](https://arxiv.org/pdf/1807.04640), Section 3.3, explicitly discuss
whole-task and universal-module solutions and motivate restricted local inputs,
hidden task specifications, and diverse problems. This supports treating these
conditions as part of the model, rather than assuming a prediction loss alone
guarantees reuse.

## Why this objective targets composition

The reward is successful prediction after recombining fixed computations. There
is no entropy-minimization term, independent-coordinate penalty, or requirement
to recover particular axes. A learned operation must remain useful when applied
to different arguments, including intermediate outputs of other operations.
Internal recodings are acceptable when they preserve this operational reuse.

The claim is not that every successful library has human-readable operators.
It is that successful frozen compositions can be demonstrated on new tasks,
with independent observations scoring the predictions. A compressed latent
alone or an independent latent alone does not satisfy that test.

For image observations, one possible extension is to define tasks by predicting
different withheld observed regions from visible regions. This uses measured
targets without factor labels or changes to the underlying world. It is a
proposed task source, not something validated by the finite checks. Arbitrary
masking tasks may be too easy or may not share the relevant mechanisms.

## Exact multi-input test

The primary test uses three separately observed bits and two unknown binary
operators. The model receives two opaque input/output tasks, not their programs
or operation names. For post-hoc interpretation, the generating functions are

\[
y_0=(x\mathbin{\oplus}y)\mathbin{\land}z,
\qquad
y_1=(x\mathbin{\land}y)\mathbin{\oplus}z.
\]

XOR reports whether two bits differ; AND reports whether both are one. Every
Boolean operator is available to search, including constants and projections:
16 possible binary truth tables, giving 136 unordered libraries of size at most
two when duplicates are included. Programs permit zero, one, or two calls,
both tree shapes, all input routings, and repeated reads. Constants and direct
input copies are valid zero-call answers. The model is not rewarded simply for
executing two calls.

The input ports and one-bit interface are supplied. These are observed inputs,
not discovered latent variables. The test concerns learning and transferring
unknown computations, not perceptual factor discovery.

### The actual support and query objective

For every library, every support-index subset of size four or six is evaluated
on each training task. The router minimizes support errors and uses a uniform
posterior over distinct tied functions. Syntactically different programs with
the same truth table are deduplicated. The outer score is query Brier loss,
which is mean squared error of the posterior binary prediction. Query labels
never choose a route or break a support tie.

The unique minimizing library is AND/XOR at both support sizes:

| Support examples out of eight | AND/XOR query MSE | Next best library | Next best query MSE |
|---|---:|---|---:|
| 4 | 0.171631 | AND/OR | 0.290584 |
| 6 | 0.107143 | AND/OR | 0.269717 |

All 136 libraries are ranked. Independent scoring of all 272 library and
support-size combinations agrees. This is the optimum for the specified
support-only router, not an optimization over arbitrary routing algorithms.
Separately, fitting complete training tables also uniquely selects AND/XOR.

### New computations using frozen operators

The library is frozen and only a program is inferred for a new function. All
support subsets are averaged, including ambiguous ones. With six support inputs
and two query inputs, all 28 possible splits are evaluated:

| New target | Frozen-library query MSE | Unique support-consistent function fraction |
|---|---:|---:|
| \(x\land y\land z\) | 0.095238 | 0.214286 |
| \(x\oplus y\oplus z\) | 0 | 1 |
| \(x\land(y\oplus z)\) | 0.125000 | 0.5 |

The XOR-only task is a new composition using the same learned XOR operation
twice. Neither mixed-operation training task supplied that program. Every
support split identifies its truth table and predicts both query outputs
correctly. Any single binary call, even with an arbitrary operator, lacks one
of the three relevant inputs and has population error at least 50 percent.
The other new tasks expose genuine ambiguity; their remaining errors are not
removed by looking at query labels.

### Trivial and bypass solutions

The exact search includes the following checks:

- Constant and input-copy answers are permitted, but cannot fit the two
  three-input training functions. Truly constant and copy targets require zero
  calls, so unnecessary composition is not credited.
- No library containing a constant or projection operator fits both training
  tasks. Duplicate operators and a single gate reused twice also fail.
- Removing either learned operation and searching all remaining routes raises
  each training task's population error to 25 percent. This tests functional
  necessity after rerouting, not merely a zero-ablation of one chosen trace.
- Omitting any observed input worsens the best possible predictor. Thus the
  targets require several independent input sources; extra dummy arguments
  cannot manufacture this evidence.
- A learned shared local one-bit code has two equivalent solutions: ordinary
  coding with AND/XOR, or complemented coding with OR/XNOR and inverse output
  coding. Constant encoders fail. The result permits equivalent encodings rather
  than demanding a particular latent axis convention.
- An unrestricted global encoder can store both training answers and make the
  readout select them without any mechanism call. This is an explicit failure
  control. The local input restrictions exclude it in the tested model.

The need for task variation is visible. With only the first training task,
three libraries fit, two of which cannot express all the new targets. With only
the second, two libraries fit and one fails the new-target family. Observing
only input 000 leaves all 136 libraries possible.

## Additional transfer and failure check

A separate finite-state example searches 14,400 libraries of two unary
permutations on five observed states. Five opaque task tables identify two
libraries differing only in module order. Both predict a new task perfectly
after support-only selection of an unseen two-call program. Four remaining
query inputs are correct with all module tables frozen. Training has complete
tables; only new-task adaptation is one-example in this demonstration.

A deliberately ambiguous four-state example searches all 65,536 libraries of
unrestricted maps. Four fit training, but only two can realize the new task.
This prevents treating a successful shared training fit as a general guarantee
of useful future composition. The complete tests and their scope are saved
with the source snapshots' hashes.

## Relation to published empirical evidence

[Bakermans et al.](https://arxiv.org/html/2510.01858v1) learn a probabilistic
model of module sequences without task identities. Their new-task procedure
keeps weights fixed and infers the sequence from observed feedback; their
experiments include new and longer operation sequences. That is evidence for
functional reuse under an episodic modular model, not evidence that an
unrestricted image encoder acquires reusable primitives.

## What is and is not established

The exact tests establish that, in a specified finite model class, ordinary
support and query prediction can select computations that are reused across
different programs and new argument configurations. The cost is accuracy,
not bits or latent independence. No true task programs or primitive labels
enter fitting or support-only routing.

They do not establish neural trainability, unknown image-variable discovery,
arbitrary task generalization, or a way to obtain reuse from one fixed target
and an unrestricted global encoder. The proposed encoder extension requires
multiple observed prediction problems, local information flow, and a bounded
mechanism interface. A task family that lacks reusable structure may provide
no advantage, which should be reported as a negative result.

Reproducible code and results:

- [Binary multi-input checker](../../check_binary_composition_reuse.py) and
  [complete scores](../evidence/binary_composition_reuse.json).
- [Finite-state transfer checker](../../check_frozen_composition_transfer.py) and
  [positive and negative cases](../evidence/frozen_composition_transfer_20261102.json).

No neural image encoder was trained for these checks. Earlier conditional
innovation results concern disentanglement and should not be counted as
evidence of functional composition.
