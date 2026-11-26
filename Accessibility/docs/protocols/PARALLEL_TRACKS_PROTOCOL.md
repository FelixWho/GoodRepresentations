# Parallel research tracks: frozen plan

[Handoff](../../resources/parallel_tracks_handoff.md). Priority is D1, D2, D3, D4,
then D5. Each track has an independent execution check and report. No positive
performance result is required to release its confirmation jobs. Failed and
negative outcomes are retained. No architecture tuning based on test outcomes.

D1, D2 and D5 reuse the completed Experiment B smoke encoders (1000–1002) and
all 24 confirmation encoders (2000–2023), without retraining them. These are
new prespecified comparisons conditional on that existing encoder/world cohort,
not a new independent replication of A–C. D3 uses new worlds, smoke 3000–3002
and confirmation 4000–4023. D4 is a three-training-seed Shapes3D proof of concept;
SmallNORB and MPI3D expansion remains deferred until this first result is reviewed.

Synthetic downstream budgets are 16, 32, 64, 128 and 512 training examples with
equal validation counts, plus an explicitly separate large-label noiseless
approximation diagnostic. Reuse B's matched splits and pair-task noise for feature
comparisons. D1 has a new, internally paired 20-target diagnostic noise vector.
World/encoder seeds, not repeated labels or individual edges, are statistical
units. Primary comparisons use paired two-sided 95% Student-t intervals within
each track; these separate questions do not support a familywise claim across
five tracks. Secondary comparisons and family breakdowns are descriptive.

## D1: information and decoder capacity

Freeze B's encoders, DSReg/higher-order maps and ICA. Compare raw observations
(16 dimensions) and each five-dimensional representation on identical diagnostic
splits. Fit linear ridge, RBF kernel ridge, and tanh networks with hidden widths
64, 128×2, and 256×3. All fit the joint 20-dimensional diagnostic target consisting
of five factors, five generating scalar functions and all ten pair targets.
Thus each diagnostic example supplies this full supervised target vector; this
is not a claim about single-task labels or unsupervised recovery.

Use the five small budgets with one common variance-0.1 label-noise realization;
add 4,096 and 16,384 noiseless training examples and equally sized validation sets.
Test targets are noiseless. Networks use Adam 0.001, 1,500 updates, batch at most
256, and validation-based checkpoint selection every 100 updates. Kernel centers
are all training inputs up to 512 and a fixed random subset of 512 thereafter:
the latter is explicitly Nyström kernel ridge, not exact full-data KRR. Select
bandwidth from 0.5/1/2 times training median distance and ridge penalty using only
diagnostic validation. Feature standardization uses unlabeled head-fit examples.

Primary diagnostic: paired absent-interaction MSE difference between raw JEPA
and raw observations for the fixed 256×3 network at 16,384 noiseless labels.
Report all decoder/budget curves, factors and generating functions separately.
A validation-selected reader envelope is a secondary diagnostic, not a test-set
minimum. Finite-reader error is an upper bound on optimal Bayes risk; residual
error cannot prove information loss. Rotation/scaling recovery maps preserve
information when nonsingular; reader differences then reflect accessibility or
numerics. Direct interaction decoding is compared with factor recovery without
assuming factor reconstruction is necessary.

## D2: features on entangled coordinates

Use oracle factors, arbitrary invertible linear mixing with condition number at
most ten, an invertible triangular nonlinear mixing, raw JEPA and recovered JEPA.
Before measuring nonlinear targets, verify full quadratic (including squares)
expressivity and covariance-normalized constrained-ridge invariance under linear
mixing to numerical tolerance 1e-7. This known algebraic control is not a novelty
claim, and does not assert sufficiency for nonlinear generating functions.

Compare quadratic15 and linear-plus-quadratic20 as larger feature spaces;
compare observation-compressed quadratic10, projected shared nonlinear10,
coordinate-dependent shared moments/neural10 and fixed tanh10 at matched width.
Primary: projected shared10 minus fixed tanh10 on raw JEPA at 128 training plus
128 validation labels. A positive practical result requires a mean reduction
at least 0.02 and a paired interval wholly below zero. The recovered-coordinate
head is a separately reported comparator. All feature fitting uses observations
without factors, graph labels or interaction targets.

## D3: multi-function coverage

Use five independent Gaussian coordinates and r=1,2,3 centered endpoint
functions, varying Fourier/spline/rational/random smooth families (six worlds
per family). A five-cycle supplies observed edges. Compare well-conditioned,
weak final singular direction, shared missing final direction, disconnected
three-node-path plus edge, and approximate sharing of sizes 0.1 and 0.3.
Total interaction coefficient energy is five across conditions. For r=1,
"ill" means weak incident evidence at factor zero (a scalar cannot have poor
condition number); "rankdef" removes its incident evidence. All original absent
pairs remain absent, so comparisons use those common reserved pairs.

Fit endpoint subspaces by cross-fitted spectral moments in a fixed 12-function
Fourier/rational/spline dictionary, exposing all 10*r² products. This is finite
basis space recovery, not unrestricted neural function learning or a certificate
of attaining a global observation-loss optimum. Compare a non-shared per-pair
moment head, an observation-selected fixed endpoint bank at matched r, and a
larger fixed bank with r+1 functions. Report the fitted dictionary's approximation
error separately; supplied r is extra structure. No hidden graph or true function
coefficients enter fitting. A relative covariance eigenvalue floor of 1e-6 is
fixed in advance to stabilize undersampled spline directions.

Primary: rank-deficient minus well-covered **worst-direction population tensor
projection risk**, averaged over the original absent pairs at r=3, paired by
world. The expected increase is tested by a 95% interval above zero, with mean
increase at least 0.02 as the practical criterion. Finite-label curves are separate
secondary outcomes, grouped by r so a world is never counted three times.
Report minimum coverage eigenvalues, space errors, approximation limits and
bound vacuity. Gaussian quadrature at 128/256/1024 nodes gives numerical sensitivity;
this is an approximate integral check, not an exact population certificate.
Spline normalization can differ at order 1e-4 under finer quadrature. Bounds apply
only to actual absent pairs with positive endpoint coverage. Approximate-sharing
checks include the explicitly computed misspecification residual eta.

## D4: Shapes3D proof of concept

Use the [official Shapes3D release](https://github.com/google-deepmind/3d-shapes),
with download checksum and source recorded in the ignored dataset manifest.
Prepare one fixed random 50,000-image subset at 32×32 resolution. Withhold the
eight object-hue/shape combinations satisfying (hue_index+shape_index) mod 5 = 0.
Each seed has disjoint 24,000 SSL-fit images, 4,096 head-fit, 2,048 reference,
2,048 validation, 512 label-fit, 512 label-validation and 4,096 IID-test images;
4,096 held-out-combination images never enter fitting or model selection.

Train a small six-dimensional CNN for 2,000 Adam updates using independent RGB
sensor-noise views and the existing alignment+SIGReg implementation (weight .05,
64 slices). This is a LeJEPA-style proof of concept, not the official large-scale
recipe. Six, the known factor count, is supplied as bottleneck width. Fit DSReg
and observation-prediction heads on frozen codes and downsampled pixel targets.
Compare raw/DSReg6; shared/projected/DSReg-shared/generic and fixed/kernel/quadratic
compact15; full quadratic21, polynomial27 and kernel128 as separate capacities.
Select the fixed compact comparator using observation validation only.

Factor annotations define splits and 15 fixed normalized pair tasks plus one
triple task after features freeze. Three paired noise draws, variance .1, and
source-only ridge selection apply to both IID and held-out tests. Main descriptive
contrast: projected shared15 minus selected fixed15 at128 on held-out pair tasks.
One smoke seed (5000) gates three new training/sampling seeds (5001–5003).
Intervals describe variability on one dataset, not independent-world evidence.
Withheld value combinations are not mechanisms absent from image generation.
SmallNORB and MPI3D are explicitly deferred until this result is reviewed.

## D5: kernelized reusable functions

Use oracle coordinates and the existing higher-order recovered JEPA codes on the
same frozen worlds. Reuse original neural/moment heads. Fit shared scalar RBF and
Matérn-3/2 expansions with 16 marginal unlabeled quantile centers per coordinate,
unlabeled median-distance bandwidth, and 2,000 Adam observation-prediction updates.
Expose ten pair features. Compare both random-coefficient kernel heads at width
ten. The separate supervised RBF KRR reference uses exact training-center span
through512 labels, then a512-center Nyström approximation at16,384; it is not
width- or readout-norm-matched to the compact heads. Validation selects its
bandwidth jointly across ten validation targets and ridge per target, with no
test-label selection. This supervised reference can share diagnostic task labels.

Primary: learned RBF minus original shared moments at128 in oracle coordinates;
success requires a paired 95% upper endpoint below zero and mean gain at least
0.002 (about one fifth of the existing oracle-head error, set before kernel runs).
Matérn, neural comparisons, function alignment and recovered-JEPA outcomes are
secondary. Retain a negative or negligible result when the existing head is
already near its noise-limited error.
No new universality or RKHS novelty claim is made.

## Execution and artifacts

All tracks launch independently after their local scientific-contract tests and
reduced execution checks. Slurm smoke jobs gate confirmation on complete finite
outputs, never favorable risk. D1 requests20 minutes for175 diagnostic fits per
world, D2 eight, D3 eight CPU minutes, D4 twelve, D5 ten; limits will be reassessed
from smoke elapsed time without changing scientific budgets. Source snapshots
and checkpoint hashes preserve each submission. Raw results, datasets and all
checkpoints remain gitignored. Per-track reports and a final synthesis run on
Slurm after their dependencies finish; no further campaign is implied.
