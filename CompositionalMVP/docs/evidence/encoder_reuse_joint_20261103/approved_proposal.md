# Testing whether mechanism reuse improves image representations

The target question is whether training an image encoder through reusable
mechanisms produces representations that support new compositions better than
the same encoder trained without that pressure. Variable recovery and actual
reuse are separate requirements. Neither good factor scores nor a successful
downstream library alone answers this question.

No experiments are authorized by this proposal-writing task. The following is
a protocol to review and fix before implementation or training.

## The experiment in plain English

1. Give one network complete images. Do not give it variables, masks, crops,
   operation names, or task formulas. Estimate its output width from training
   pixels rather than supplying the true variable count.
2. Train it on several observed image-to-number prediction problems. In the
   reuse condition, two shared learned binary functions must solve those
   problems through short compositions. Prediction errors must update the
   entire image encoder as well as those functions.
3. Compare against the same encoder with its task gradient blocked, against
   independently learned functions for each task, and against ordinary
   task-specific quadratic predictors. Give all conditions the same
   images, outcomes, base image-learning loss, and number of encoder updates.
4. Freeze the encoders. Discard their original prediction heads and fit the
   same fresh reuse learner on each encoder's codes. This measures the
   representation, separately from how well its original head was trained.
5. Ask the fresh, frozen library to perform new computations. New examples may
   choose a wiring program; they may not change encoder or mechanism weights.
   Use separate images to measure accuracy. Independently check which physical
   variables each coordinate contains and whether the claimed functions are
   actually needed.

The images are a controlled synthetic starting point. Scalar task outcomes
supervise representation learning; this is not fully unsupervised discovery.
The source tasks and the binary arithmetic class are substantive priors.

## Hypotheses and conclusions the experiment can support

The primary hypothesis is that shared-mechanism training improves the encoder
itself. Its representation must outperform the controls under a common fresh
readout, not merely under the library jointly trained with that encoder.

The second hypothesis is functional: the learned library can apply one learned
body to different variables and intermediate results on withheld computations.
This is tested with frozen weights, independent outcomes, and module-removal
controls. Higher independence, lower reconstruction error, or smaller bit cost
cannot substitute for this test.

These are finite empirical hypotheses for a specified class. There is no claim
that every global minimum excludes entanglement or that an unrestricted
whole-image encoder cannot encode task answers. Those are failure possibilities
the measurements must detect.

## Images and supervision boundaries

Use an extension of the existing overlapping-texture image family, with three
independently generated renderers containing three, four, and five hidden
Gaussian factors. These are the generator's private dimensions \(n\), never
the encoder's supplied width \(d\). Images are complete \(24\times24\) arrays.
There are no separate
inputs or heads assigned to individual factors. These are deliberately
favorable structural benchmarks, not realistic physical dynamics.

Keep the previous nonlinear pixel map
\(x=0.5+0.45\tanh[(b+Az+B\tanh z+C\sin(1.3z))/2]\).
Use one global dependency mask and \(n-1\) compact elliptical masks with
centers \(0.25(\cos\alpha_i,\sin\alpha_i)\), angles
\(\alpha_i=2\pi i/(n-1)\), and semiaxes 0.95 and 0.70, sampled on the same
24-point grid on each image axis. The bump inside each ellipse is
\(\exp(-0.12/t)\) for normalized ellipse interior \(t>0\), zero outside.
Draw the masked pattern coefficients with the existing sinusoidal-plus-random
rule; normalize the columns of \(A,B,C\) to 14.4, 1.728, and 1.152.
The private generator checks distinct footprints and
\(\sigma_{\min}(A)>\|B\|_2+1.3\|C\|_2\) before releasing any data.
If necessary, redraw coefficients using the next generator seed solely to
satisfy those mathematical renderer conditions. No method score selects a
renderer. Use initial renderer seeds 731, 732, and 733 respectively, and data
seeds 20261103, 20261104, and 20261105. No clean-run training targets are noisy.

For each of the three datasets, run the fixed pixel-only local-PCA dimension
rule with maximum width eight and neighborhood sizes 32, 64, and 128. Use the
median log-gap rule already specified in the previous MVP. Keep its selected
width even when wrong. All conditions within a dataset use the same estimated
width. Disagreement across scales, a boundary selection, or an incorrect
dimension is reported as a failure rather than repaired using private labels.

Paired-image data follow the same stationary Gaussian observational-pair law
as before, with shared-parent coefficient 0.9 for every factor. No factor is
singled out or manipulated. The base image loss aligns pair codes and penalizes
departure from a standard Gaussian. This is representation learning from
correlated observations, not forecasting the next image or state.

Only the generator and a separate grader may read factor arrays, renderer
coefficients, support masks, and program formulas. Learners receive full images,
pair membership, opaque task IDs, and observed scalar outcomes. Task IDs choose
source training episodes or ordinary control heads; the encoder never sees a
task ID, a desired outcome, support labels, or shared per-batch state.

No learned teacher supplies the targets. The scalar outcomes are direct
measurements of the simulated state for the same input image. If an oracle
factor diagnostic is later needed, its files and conclusions remain separate
from the image-based results.

Each dataset contains 16,384 paired training observations, 2,048 validation
pairs, 4,096 independent unlabeled calibration images, and 2,048 factor-grading
test images. Each source task has 1,024 training and 512 validation images.
Each target task has 1,024 separately generated images; task support and query
rows are drawn only from these. None of the calibration, validation, or test
rows participates in a source gradient update. The rank estimate uses the
first 8,192 paired training images only, with 48 anchors and seed 149.

## Source tasks and genuinely withheld compositions

Let \(S(a,b)=(a+b)/\sqrt{2}\) and \(P(a,b)=ab\) name the private generator's
functions. Neither name nor formula goes to the learner. Source tasks contain
mixed trees \(S(P(a,b),c)\) and \(P(S(a,b),c)\), with several argument bindings.
There are six source tasks. In the following generator-only specification,
\((i,j;k)\) means the inner operation reads \(z_i,z_j\) and the outer operation
also reads \(z_k\). Coordinate numbers never appear in the public task data.

| Private dimension | Three \(S(P(\cdot,\cdot),\cdot)\) source bindings | Three \(P(S(\cdot,\cdot),\cdot)\) source bindings |
|---|---|---|
| 3 | \((0,1;2),(0,2;1),(1,2;0)\) | \((0,1;2),(0,2;1),(1,2;0)\) |
| 4 | \((0,1;2),(0,2;3),(1,3;0)\) | \((0,1;2),(1,2;3),(0,3;2)\) |
| 5 | \((0,1;2),(1,3;4),(2,4;0)\) | \((0,3;4),(1,2;3),(0,2;4)\) |

The key targets are \(P(P(a,b),c)=abc\) on every unordered factor triple.
Neither this repeated-product tree nor repeated-addition trees occur among
source tasks. All latent triples vary independently under the same Gaussian
law, so a cubic target requires information about three distinct variables.
Repeated addition is also reported for every sorted triple, using its first
two coordinates in the inner sum. It is linear and cannot be the main evidence
for composition. For each mixed family at private dimensions four and five,
enumerate \(i<j\) and \(k\notin\{i,j\}\), remove source bindings, sort the
remaining triples lexicographically, and take the first six. These twelve
targets test new bindings, separately from new operation trees. Dimension
three has no withheld mixed bindings. Primary cubic targets number 1, 4, and
10 across the three datasets; their unequal counts do not change dataset weights.

Before generating data, canonicalize the private polynomial formulas and verify
that no target is algebraically equal to any source task. Source and target
images, source validation images, support rows, and query rows are disjoint.
The perceptual data cover the full state law. The primary shift is the
computation, not an unseen visual configuration; claims must use that wording.

## Model and objective that really train the encoder

All conditions use the same whole-image 96-96 tanh MLP and estimated width.
Input pixels use one scalar mean and standard deviation fitted on paired
training images. The base loss is exactly the previous
\(0.95\mathbb E\|E(x)-E(x')\|^2/(4d)+0.05\mathcal L_{\rm CF}\): per-view
sliced characteristic-function Gaussian matching, 64 fresh random directions,
17 quadrature points from zero to three, and batch size 256. The two views are
not pooled for estimating that penalty. There is no
task-conditioned encoder, skip connection from pixels to a head, BatchNorm,
support-dependent normalization, or query-dependent router.

In the reuse condition, write \(u=E_\theta(x)\) and learn two shared functions

\[
m_k(a,b)=c_{k0}+c_{k1}a+c_{k2}b+c_{k3}ab,
\qquad \sum_{j=1}^{3}c_{kj}^2=1.
\]

The norm fixes internal units; the coefficients and module identities are
learned from exchangeable random initializations. Input units are maintained by
the base Gaussian penalty. One source-learned global output scale and bias are
shared across tasks. Bound \(|c_{k0}|\) by four and the output log-scale and
bias by 2.5 and four, using the existing smooth bounded parameterizations.
Scalar mechanism interfaces use float32, not arbitrary-precision real codes.
There are no per-target continuous calibrations in the tested reuse method;
the explicitly named predictor baselines below may fit their allowed weights.

A program may make zero, one, or two calls, choose either tree shape, read any
coordinates in either order, and make finite explicit sign choices. Two-call
trees read three distinct coordinates. One-call programs include repeated
coordinates, making squares legitimate competitors. Constants and coordinate
copies are allowed. The grammar and coefficient norm are supplied priors,
not discoveries. No input or intermediate forward clipping is allowed in the
primary method or probes: it would insert an extra function into the grammar.
Parameter bounds and gradient-norm clipping at ten are optimization controls;
their exact values remain fixed across comparable heads. Nonfinite runs remain
reported failures; they are not silently repaired by clipping predictions.

For source task \(t\), choose a program using its support examples only:

\[
p_t=\arg\min_{p\in\mathcal P}
 \frac{1}{|S_t|}\sum_{(x,y)\in S_t}
 \left[P_{p,\phi}(E_\theta(x))-y\right]^2.
\]

Then update both the encoder \(\theta\) and mechanism parameters \(\phi\)
on different source query examples:

\[
\mathcal L(\theta,\phi)=\mathcal L_{\mathrm{image}}(\theta)
 +\lambda\frac{1}{T}\sum_t\frac{1}{|Q_t|}
 \sum_{(x,y)\in Q_t}
 \left[P_{p_t,\phi}(E_\theta(x))-y\right]^2.
\]

Program choice is treated as fixed for its gradient update. Code tensors on the
query path must remain in the autograd graph; they cannot be cached as NumPy
arrays or passed through the old detached DSReg adapter. A detached soft top-eight
route mixture during the first 35% of source training is an optimization aid;
the remaining training and all evaluation use one hard program.

All conditions start from identical random encoder weights and receive 2,000
base-only warm-up updates, followed by 8,000 source-stage updates. The warm-up
is fixed before seeing factor scores. No DSReg-produced variables or oracle
inputs initialize the encoder. This tests learning during a specified
continuation from a common short image-only warm-up, not just frozen downstream
transfer. The entire encoder remains trainable in the source stage. The primary
encoder checkpoint is the fixed final update for every arm, regardless of
validation performance; different head losses cannot choose the primary encoders.

After the common warm-up, fit one frozen per-coordinate mean and standard
deviation on unlabeled calibration codes, shared by all four arms. Incorporate
this fixed affine map into \(E_\theta\) for all subsequent source losses and
base losses. It supplies units, not variable identities; no full whitening or
DSReg fit occurs before or during source training.

Use \(\lambda=1\). Pool all six source-training outcome arrays to fit one
global scalar outcome mean \(\mu_y\) and standard deviation \(s_y\); use
\((y-\mu_y)/s_y\) in every source and readout objective. Never fit per-task or
target-dependent outcome units. Raw-unit prediction restores the same affine
map. Encoder learning rate is 0.0015 for warm-up and 0.0003 during the source
stage; mechanism rate is 0.025. No
target-based tuning is permitted. Fixed counts and all learning curves are
retained, even when optimization fails.

For each five-update source block, independently sample disjoint sets of 64
support and 128 query rows for each of the six tasks, without replacement
within the block. Reuse those row sets for its five updates. At the start of
each block, select routes from current support codes and outcomes, then hold
them fixed for those five query-gradient updates. Sample a fresh base batch
of 256 paired observations for every update. Share all row streams across arms
within a dataset/encoder seed. Break exact route ties by fewest calls, then a
fixed canonical program index independent of outcomes. During soft warm-up,
choose the best eight routes with weights detached from the encoder, using
the previous exponential temperature schedule from 0.15 to 0.002.

## Comparisons that isolate the source of improvement

| Condition | Task loss changes encoder | Source head | Question it answers |
|---|---|---|---|
| Image-only encoder | No; use detached codes for its trained source head | Two shared mechanisms | Does adding the reuse gradient help beyond base image learning? |
| Independent mechanisms | Yes | Two mechanisms per task, independently parameterized | Does sharing reusable bodies help beyond the same local computation with task supervision? |
| Ordinary task prediction | Yes | Separate support-fitted quadratic predictor for each task, including squares and cross terms | Does reuse help beyond a flexible predictor of the same outcomes? |
| Shared reuse | Yes | Two shared mechanisms across all source tasks | Proposed treatment |

The image-only arm still trains its source library on detached current codes,
so a readout-training failure cannot masquerade as encoder learning. Every
encoder gets the identical base updates, images, task episode splits, and
normalization. Control heads get the same source outcome opportunities and
encoder-update count. The independent control has more learned head
parameters; this is disclosed rather than called parameter matching. Encoder
capacity and representation width are exactly matched. Count FLOPs and time
as well as updates; do not claim equal compute from equal step counts.

For the ordinary predictor, form all degree-zero, degree-one, and degree-two
monomials of the current encoder code. For each source block, fit a separate
ridge predictor on exactly its 64 support rows, with ridge 0.001 and an
unpenalized intercept. Predict its 128 query rows and differentiate query MSE
through the ridge solve and encoder, including support features. This arm
receives exactly the same support/query outcome rows and trains on the same
query prediction target as the reuse arms. Its continuous support adaptation
and quadratic head are intentionally more flexible; there are no shared binary
mechanism bodies. It uses a new ridge solve on each encoder update, no private
factor inputs, and no persistent head optimizer. Store the final fitted source
heads for audit, although the common representation assay discards them.

The quadratic control can express every source target given the physical
factors, so it is not a deliberately incapable baseline. The independent-
mechanism control retains the same per-task hypothesis class while removing
cross-task weight sharing. Together these distinguish a reuse benefit from
ordinary task supervision or simple algebraic readout restrictions.

## DSReg and evaluation of the representation itself

DSReg remains a label-free rotation fitted to observed pixels and a fixed
encoder. It is applied after source training to every condition, with the same
anchor samples, neighborhood budget, optimizer restarts, and selection rule.
It does not block the earlier reuse-to-encoder gradient. No mid-training axis
refits change the library's coordinate convention.

This follows the official estimator's scope. Its [paper](https://arxiv.org/html/2610.09457)
requires a representation identified up to rotation and appropriate dependency
structure; the paper's jointly trained rotation head does not send gradients
into the encoder. Adding our task loss may violate its premise. We therefore
measure recovery and retain failures, rather than inherit an identifiability
guarantee for this new combined objective.

The following are different representations and must not be conflated. Fit
all final statistics on the 4,096 unlabeled calibration images after freezing
the final encoder. Let \(\mu_u\) and \(C_u\) be its mean and sample covariance.

| Name | Code | Use |
|---|---|---|
| Training output | \(u=E_\theta(x)\), including its frozen warm-up affine units | The actual jointly trained library; raw coordinate grading |
| Standardized axes | \(v_j=(u_j-\mu_{u,j})/\sqrt{C_{u,jj}}\) | Common fresh readout before any axis mixing; direct-axis grading |
| Whitened mixture | \(h=(u-\mu_u)C_u^{-1/2}\) | Common fresh readout control for whitening; not direct-axis discovery |
| DSReg axes | \(z=hR^\top\) in row notation | Primary common-readout endpoint and primary factor-recovery gate |

Use a variance/eigenvalue floor \(10^{-6}\) before taking either inverse square
root. Report when that floor activates; an
inactive/duplicate coordinate is not repaired by replacing it with a true
factor. Fit \(R\) with the pinned official local-Jacobian DSReg estimator:
256 anchors, all 4,096 images as neighbor pool, 128 neighbors, ridge 0.001,
eight restarts of 1,000 updates, and no pixel subsampling. Anchor row indices
and seeds are paired across arms; actual neighbor indices may differ because
the representations differ. No renderer derivatives enter the fit.

The grader reports all four bases. Per-coordinate standardization preserves
axis identity; full whitening does not. Post-processing never uses target
support/query images or any factor labels. A gain present only after DSReg
supports the combined pipeline's utility, not direct physical-axis discovery
by the reuse loss alone.

For the primary representation assay, discard all source heads and fit the
same fresh shared-mechanism library for each of the standardized, whitened,
and DSReg bases. Do not add another feature normalization inside that learner.
Use the same initialization seeds, source row streams, 600 updates and three
restarts, and grammar. Choose its checkpoint/restart using a fixed source
validation episode (64 support, 128 query per task) scored every 50 updates.
The source-training episode protocol is the same five-update block procedure
as above, with the first 35% soft and the rest hard. All heads predict the
same globally standardized outcome; raw-unit restoration uses only
\(\mu_y,s_y\). These new heads cannot update the
encoder. This common assay isolates the learned representation from its
original head's parameters and training time.

For a separate operational-reuse assay, retain the treatment's actual jointly
trained library in its exact training-output coordinate system and test it
frozen, including its original global output calibration. Do not
apply DSReg and silently keep a now-incompatible library; the common fresh
assay is the separate way to measure post-DSReg codes.

## Measurements and decision rule

New tasks get 32 and 128 support image/outcome pairs to choose one program;
512 independent queries measure its error. No encoder, library, normalization,
or output calibration changes on those tasks. At a given support size, all
conditions and assays use the same support/query rows for a paired seed. Draw
one row permutation per target and seed: its first 32 or first 128 rows are
nested support sets; rows 128 through 639 form the same 512-row query set.
All remaining rows are unused. Target query outcomes grade only after routes
and predictions are committed. No target-image moments recalibrate any code.

Primary endpoint: mean normalized MSE on the novel cubic tasks at 128 support
examples under the common fresh readout, after DSReg. Also report its original-
basis counterpart, all other target families, and both support budgets. NMSE
means MSE divided by that query set's outcome variance; use equal task weights,
then equal dataset weights rather than letting the larger factor count dominate.

The fixed warm-up output is also graded and passed through the same common
readout as a learning-curve reference. A treatment-versus-control difference is
not described as an absolute improvement if both deteriorate from that shared
starting point. For a positive improvement claim, the final treatment's cubic
NMSE must also be lower than this common starting reference.

Use three independent renderer/dataset instances (the predetermined dimensions
three, four, and five) and three paired encoder seeds per dataset. No seed or
dataset is dropped. Report paired differences, every dataset mean, and seed
spread. This is nine paired training comparisons but only three independent
datasets, so it does not justify broad population significance claims.

Evidence in favor requires all of the following, fixed before any new run:

- The shared-reuse encoder beats each of the three controls by at least
  0.02 absolute NMSE and 20% relative NMSE on the primary endpoint, with the
  same direction in all three dataset means and at least two of three seeds
  per dataset. Report individual task failures as well as means.
- Shared-reuse cubic NMSE is at most 0.05. A smaller improvement that misses
  this accuracy criterion is partial progress, not successful end-to-end reuse.
- Mean held-out one-coordinate factor \(R^2\) is at least 0.95 with no
  factor below 0.90, for every dataset. Factor matching and affine calibration
  are fitted on grading-only training factors, then fixed for grading test
  images. The gate is post-DSReg: take each seed's mean across physical factors,
  require its dataset's seed mean to exceed 0.95, and require every individual
  seed/factor score to exceed 0.90. Report full multivariate linear recovery
  separately; it cannot
  substitute for individual-coordinate recovery.
- The actual jointly trained treatment library also predicts new cubic tasks
  at NMSE at most 0.05 and passes the necessity controls below. Otherwise the
  result is a representation improvement but not demonstrated reuse of the
  trained library.

The same treatment run must satisfy encoder-utility and functional-reuse
requirements; passing different requirements in cherry-picked runs is not a
joint success. The physical-variable gate applies to post-DSReg codes. Raw
coordinate scores determine whether the narrower direct-axis claim is also
supported. Correct dimension estimation on all three datasets is required for
the full unknown-variable pipeline claim.

If controls already achieve the accuracy ceiling and no treatment advantage
appears, the conclusion is no demonstrated added encoder benefit in this
setting. Do not weaken the task or select a worse baseline to manufacture room.
The source/probe diagnostics below govern whether a poor result is an assay
failure or a negative fixed-budget outcome; a plateau cannot prove a global
optimum or justify a universal statement about this objective.

## Probe validity and optimization diagnostics

After every main model and primary prediction file is frozen, a separately
isolated positive diagnostic supplies true factors to the same common-readout
algorithm for each dataset. It uses the same source outcomes, task definitions,
support/query rows, global outcome units, 600-by-three budget, and mechanism
class. Its factors are standardized on its own training calibration factors,
without an encoder or DSReg fit. It uses the true count only inside this
diagnostic; its grammar matches the main one when the pixel estimator was
correct. Factor arrays never enter any main process, and diagnostic results
cannot tune a main checkpoint or budget.

The positive diagnostic must attain cubic query NMSE at most 0.01 at both
support sizes on every dataset, and mean source-validation NMSE at most 0.01.
Failure makes the bounded readout assay inconclusive at this budget for the
affected dataset; it cannot be counted as evidence against image learning.
Wrong estimated dimension remains a separate failure of the count-discovery
pipeline, even if the true-width diagnostic passes. No replacement with oracle
inputs counts as success. No diagnostic will be run during proposal review.

For each main training arm, report fixed hard-prediction source-validation
NMSE and base loss at source updates 2,000, 4,000, and 8,000; the validation
episode is fixed and disjoint from training. Source validation NMSE above 0.10
at the final checkpoint is labeled unresolved source fit, not proven
optimization failure. A relative decline of over 5% from update 4,000 to 8,000
is labeled still improving. A worse final result remains a failed fixed-budget
attempt, regardless of that label. No extra training follows automatically.

For the treatment and supervised controls, log per-layer gradient norms from
the image loss and task loss separately, plus their cosine and the ratio of
their aggregate norms before clipping. Report median and range over the first
and last 1,000 source updates. A treatment ratio below 0.01 or above 100 is
flagged negligible task pressure or task dominance. The experiment still tests
the specified \(\lambda=1\) procedure; it does not settle all possible loss
weights. The fresh probe's complete restart histories and source-validation
scores remain available. Success of the positive diagnostic establishes its
ability on ideal factors, not an oracle optimizer for arbitrary entangled codes.

## Failure and shortcut checks

| Pitfall | Required check and interpretation |
|---|---|
| Reuse loss never trains encoder | Before any future full run, a reuse-only backward/update on a nondegenerate fixture must produce finite nonzero gradients and parameter changes in every encoder layer; the detached arm must have none. Hold routes fixed and change source query labels: the encoder's reuse gradient must change. Trace actual optimizer membership and code tensors, not only a flag. |
| Source head accounts for all improvement | Common fresh-readout comparison discards every trained head; original-head success alone fails the encoder claim. |
| Just extra supervision | Same-outcome quadratic and independent-mechanism controls must be beaten. |
| Just disentanglement or compression | Same width/base Gaussian loss in all arms; factor scores alone never pass. Require new nonlinear function accuracy and functional module necessity. |
| Whole-image encoder stores answers | Encoder has no task channel. On new tasks, compare constant, support-fit single-coordinate affine, support-fit one-coordinate spline, dense linear, and zero/one-call predictors including squares. The shortcut margins below must hold. Predicting source answers from a code is not itself a failure: legitimate factor codes do that too. |
| Packed variable, duplicate coordinates, or collapse | Report per-factor and full-linear recovery, code variance/covariance spectra, the one-coordinate probes, and coordinate-deletion rerouting scores. Full physical-variable recovery is required; code rank alone is insufficient. A bad score for a bounded reader does not prove missing information. |
| Decorative calls | In each cubic assay, the same body must be called twice. Remove that body, reroute from support, and require NMSE to rise by at least 0.20; removing the other body changes NMSE by at most 0.01. Each new mixed family must use both bodies and lose at least 0.10 NMSE after removal of either. Apply margins per dataset mean, not just a favorable task. |
| Scaling tricks | Unit-norm nonconstant coefficients, common output calibration, fixed training normalization, code moments, and logged clipping. Report all effective coefficients and their scale conventions. |
| Target-query leakage or task embedding | No query-dependent route; target support and query disjoint. Changing held-out target query labels must leave all trained weights, routes, normalization, checkpoints, and predictions unchanged, while changing evaluation errors. This invariance does not apply to source query labels, which train the encoder. No encoder access to task IDs. |
| Data or augmentation shortcut | Add independent pixel noise of standard deviation 0.002 to query images and to factor-grading images, keeping clean supports and fixed calibrations. Require mean cubic NMSE increase at most 0.01 per dataset and factor mean R² drop at most 0.01. Report clean/noisy scores; failure means fragile clean-image evidence, not robust success. Verify no renderer metadata enters learners. Large appearance changes remain out of scope. |
| Chosen variables or count hidden in setup | Pixel-only rank estimate, cap eight fixed for all datasets; never repair dimensions, match coordinates, or choose active slots from labels. All private formulas remain generator/grader-only. |
| Wrong teacher targets or forecasting substituted | Direct same-image scalar measurements; no learned teacher and no next-step prediction objective. |
| Stronger optimization mistaken for objective benefit | Same encoder update and label budgets; retain source and base-loss curves at fixed 2k/4k/8k source milestones and all restart results. Additional training would be a separately registered follow-up for all arms. |
| Source-outcome learning confused with image learning or architecture priors | A shuffled-source diagnostic separately grades its actual frozen shuffled-trained library and its encoder under a clean common readout. Only the former is a negative mechanism-learning control; useful clean-readout features are legitimate. The detailed interpretation below prevents treating them as the same test. |
| True factors silently replace images | Any oracle control is a separately named diagnostic, cannot tune the main method, and cannot count as image-based success. |

For an additional target-only scratch control, freeze the treatment encoder
in its training-output basis and initialize a fresh two-body library for each
target. Split its support into equal inner-support and inner-query halves;
use only those rows to fit mechanisms and choose checkpoints/restarts, with
600 updates and three restarts. Final routing uses all target support; the
same 512 outer queries grade it. Save every scratch checkpoint and its support
partition. Its update count matches the common source probe but its FLOPs and
label experience do not: the transferred library saw six source tasks, whereas
scratch sees only this target's support. A lack of advantage over scratch means
no demonstrated sample-efficiency advantage; it does not erase verified use
of a previously frozen body.

For shortcut probes, use the same fixed query rows and supports as the tested
method. The single-coordinate affine baseline fits
\(\hat y=\alpha u_j+\beta\) for each coordinate on target support and chooses
the coordinate by support error. The one-coordinate nonlinear baseline uses
a linear spline with 16 interior knots at calibration-image quantiles
\(r/17\), \(r=1,\ldots,16\), ridge 0.001, and an unpenalized intercept;
fit each coordinate and select by support error. These baselines may adapt
continuous parameters and therefore are diagnostic competitors, not instances
of the frozen reuse algorithm. Queries never select their coordinate or weights.
Dense linear uses all coordinates and the same ridge/intercept convention.
Zero/one-call search uses the frozen library and global calibration only.

In both the primary DSReg/common-readout assay and the actual-library/training-
output assay, cubic NMSE must beat the best of those shortcut predictors by
at least 0.20 in every dataset mean at 128 support. Otherwise the low error
does not demonstrate a need for the claimed composition. Report every baseline,
not only its minimum. Coordinate deletion is descriptive: correlated encodings
can make a variable survive deletion, so this is not a test of causal influence.

Generic functional reuse is judged by body identity, accuracy, and removal
effects, without requiring a human operator name. For a separate physical-
operator interpretation on DSReg axes, call a body product-like only if
\(|c_3|\geq0.9\), \(|c_1|,|c_2|,|c_0|\leq0.1\); call it sum-like only if
\(|c_3|,|c_0|\leq0.1\) and \(|c_1|,|c_2|\geq0.6\). Signs are handled by
the explicit program sign choices. A claim of composing the physical product
also requires the train-matched factor triple and physical cubic sign to be
correct. If naming fails but functional gates pass, report functional reuse
without that physical-operator claim. Apply raw-coordinate matching only when
its factor scores justify it; do not transfer post-DSReg matching to a raw library.

Analytically, for independent zero-mean unit-variance \(a,b,c\), the optimal
constant predictor of \(abc\) has NMSE one, and
\(\mathbb E[abc\mid a,b]=0\). Thus even a flexible predictor missing any true
factor has population NMSE at least one. Any degree-two polynomial of the true
factors is orthogonal to \(abc\), so squares and linear fits cannot solve this
target either. These facts motivate the cubic test. They do not transfer
automatically to a learned coordinate that may already encode the answer;
the actual-code shortcut probes and factor-recovery gates are essential.

The shuffled-source diagnostic starts from the same common warm-up and uses
the treatment's source-stage algorithm, but permanently permutes outcomes
within each source-training task and independently within each source-validation
task, with seed \(90000+s\). Its fixed final checkpoint never sees clean source
outcomes for selection. Its original frozen library is graded on clean target
support/query tasks with the same route-only adaptation. If it matches the
clean treatment's cubic accuracy and necessity gates, do not claim that clean
source outcomes were needed to learn the mechanism bodies; architecture priors
or leakage need investigation. Matching is defined here as pooled cubic NMSE
no more than 0.02 above the treatment, with both passing the 0.05 accuracy gate.

Separately, freeze that diagnostic encoder and apply the usual clean common
readout assay. It may legitimately succeed because base image training and
DSReg can retain useful factors. This result is descriptive, not a fourth
mandatory encoder comparator and not required to fail. The three primary
comparators remain those in the comparison table. Do not conflate reuse of
the original shuffled-trained bodies with learning new bodies from clean
outcomes during the common-readout assay.

The earlier one-factor counterexample also remains relevant analytically:
\((s,s^2,s^4)\) supplies three distinct coordinate indices, whose cross-products
give \(s^3,s^5,s^6\), despite describing only one underlying variable. This
is why distinct leaves and low reconstruction error alone are insufficient.
Our main worlds contain independently varied physical factors, and grading
requires all of them to recover, the count to be correct, and a new cubic
depending on three different factors to be predicted. In a one-factor world,
the three-coordinate example would fail the correct-count criterion; recovering
\(s\) in one coordinate would not establish three recovered variables. This
is an analytical rejection case, not an additional experiment or a proof that
all possible entangled solutions are excluded.

The global-encoder answer-bank concern is a reason for these rejection tests,
not a reason to freeze the encoder during the experiment that is meant to
train it. An entangled encoding that truly supports the same bounded reusable
operations is computationally reusable; it is reported separately from success
at recovering the physical variables. No universal theorem excludes it here.

## Checkpoints and implementation acceptance before future training

No implementation or training is part of the current proposal-only task.
When implementation is separately authorized, archive the data-generation
specification, code, config, split manifests, metric definitions, and this
protocol before looking at new outcomes. Check the backward path, excluded
private inputs, budgets, query-label invariance, and frozen target evaluation
with small implementation tests before any full training.

The primary encoder and actual jointly trained library are the fixed final
source-update checkpoints for every condition. Validation curves are diagnostic
and never choose a primary encoder. Common fresh-readout selection uses the
identical source-validation rule already specified for all arms and bases.
Any source-selected encoder analysis is secondary and cannot replace the final-
checkpoint comparison. Factor scores, novel task outcomes, and oracle controls
never select hyperparameters, budgets, or checkpoints. Save each head and encoder,
including all control and scratch checkpoints needed to reproduce comparisons.

Record encoder seeds 0, 1, and 2. For each seed, pair base/image sampling with
seed \(30000+s\), source block sampling with \(60000+s\), DSReg with
\(40000+s\), and fresh-readout initialization/sampling with \(80000+s\),
using disjoint named random streams inside each phase. Restarts and program
enumeration order are deterministic. The final saved ordinary-control heads
are recomputed once from the last block's support with the final frozen encoder
so their coefficients and feature map describe the same checkpoint.

## Relation to the earlier objective work

[Modular meta-learning](https://proceedings.mlr.press/v87/alet18a.html) supplies
the operational pattern of learning shared modules and composing them on new
tasks. The additional encoder experiment, control arms, and physical-variable
checks here are our proposed extension, not results established by that paper.

The [Bengio coauthored complexity framework](https://arxiv.org/html/2410.14817v3)
motivates compositional representations through shared descriptions and
multitask structure. It does not turn compression into an empirical proof of
reusable composition for this encoder. Our decision rule uses actual frozen
transfer rather than description length as its evidence.

The [previous image run](../../../results/encoder_reuse_joint_20261103/IMAGE_DSREG_MVP_REPORT.md) is a frozen-encoder
downstream control. Its numbers cannot answer the new encoder-gradient
comparison and will not be pooled with new runs as treatment evidence.
