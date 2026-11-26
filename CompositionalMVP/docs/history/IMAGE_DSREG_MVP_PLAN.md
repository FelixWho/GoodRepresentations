# Image variable discovery followed by frozen mechanism reuse

This MVP starts from whole synthetic grayscale images. It tests whether an
unlabeled image encoder plus DSReg recovers hidden variables well enough for a
separately learned arithmetic library to reuse them in new computations.
The setup was explained in chat before any image-encoder training began.

## Learner inputs and private grading information

The public data contain complete 24 by 24 images, paired-image membership,
opaque task IDs, and scalar task outcomes. They contain no factor values,
factor count, masks, renderer coefficients, operation labels, or task programs.
The simulator writes those items to separate grading files. The perception and
reuse learner never open the grading files. Source scalar outcomes supervise
mechanism learning; the entire pipeline is therefore not fully unsupervised.

The image renderer produces overlapping spatial textures with exact distinct
dependency footprints and generic nonlinear effects. The latent law is standard
Gaussian. Pairs are two independent OU successors of a shared unobserved state,
with the same correlation parameter 0.9 for every factor. This matches the
Gaussian paired-view premise used by the DSReg benchmark. No single-factor
intervention or segmentation label is supplied during learning.

The renderer is a deliberately favorable structural benchmark, not a natural
image or realistic mechanics dataset. The latent Gaussian process is used for
representation pretraining; task compositions are separate observed scalar
measurements. Variable labels only grade recovery.

## Representation dimension without the true count

The maximum dimension is eight. A fixed multiscale local-PCA rule operates on
training pixels only: 48 anchors, neighborhoods of size 32, 64, and 128, and the
largest median logarithmic singular-value gap. A fixed random projection only
finds neighbors; spectra use original pixels. The rule and all spectra are
saved. It selected four dimensions consistently across the three scales.
This is an empirical dimension heuristic, not a DSReg theorem for unknown
dimension; a wrong selection remains a failure and is not repaired using labels.

## Whole-image encoder and DSReg

Three fixed seeds train a 96-96 tanh MLP on complete images for 10,000 Adam
updates. No crop, object-specific head, or part assignment is used. The loss is
0.95 times paired alignment divided by four plus 0.05 times a per-view sliced
characteristic-function Gaussian penalty. Paired views are not pooled when
estimating the penalty. Checkpoints use only an unlabeled validation objective.

The selected encoder is frozen. Raw images and its embeddings fit local ridge
Jacobians using 256 anchors, a 4,096-image neighbor pool, 128 neighbors, and
ridge 0.001. The pinned official DSReg optimizer uses eight restarts of 1,000
steps, selecting by its label-free objective. Neither renderer derivatives nor
factor matching enter fitting. The final affine rotation and encoder are frozen.

The implementation uses the practical estimated-Jacobian L1 criterion. Success
would be empirical evidence, not an assertion that exact population support
minimization was achieved. The pinned upstream source and its hashes accompany
the experiment.

## Reuse objective and withheld computations

Each task supplies whole images and scalar outcomes. The learner only receives
the frozen image codes plus those outcomes. Six source tasks involve mixed
two-operation trees on different sets of hidden factors. The generator uses a
unit-variance sum and a product; their identities and variable bindings are
withheld from the learner.

The shared library contains two learned scalar binary functions of the form
\(c_0+c_1a+c_2b+c_3ab\). All coefficients are learned. The three nonconstant
coefficients have unit Euclidean norm, a common output-unit convention that
includes normalized addition, multiplication, and other functions without
labeling which operation a module should implement. This removes an internal
scale ambiguity. A single source-learned output affine calibration is frozen
with the library. This is a restricted arithmetic class, not general operator
discovery.

The learner searches programs with zero, one, or two calls. Two-call programs
may use any ordered triple of distinct learned coordinates, either tree shape,
either operation at each node, and charged leaf/root signs. One-call controls
also allow repeated coordinate reads, so squares are available as competitors.
At dimension four, the signed grammar contains 3,339 programs. There are no
target-specific continuous parameters or raw-image bypasses.

Source fitting alternates support-selected routes and query-gradient updates
of the shared coefficients for 600 updates and three restarts. Source
validation alone selects checkpoints. New tasks receive 32 or 128 support
examples to choose a route; 512 separate query examples grade that route.
Neither the encoder, rotation, library, nor output calibration may change.

Repeated-sum and repeated-product trees are withheld from source mechanism
training; new mixed trees also use unseen argument bindings. Repeated product
is a genuinely new cubic computation. Repeated sum is linear, so a dense linear
readout should be competitive and is included. Perception and source inputs
cover the full Gaussian state law. The experiment withholds computations,
not an orthant of perceptual states.

## Verification and interpretation

Grading-only factor evaluation fits a signed Hungarian coordinate matching and
one-dimensional affine coefficients on training states, then fixes them for
fresh test images. It reports every factor, missing factors, mean and worst
test R2, and a full linear reader of the entire code. The full linear reader
diagnoses whether the pre-DSReg representation approximately satisfies the
linear-identifiability premise. It is never fed to reuse learning.

Useful gates are mean single-coordinate test R2 at least 0.95 with no factor
below 0.90, and held-out repeated-product NMSE below 0.05 with a material
advantage over the one-call and constant controls. These are empirical success
criteria, not checkpoint selectors. All seeds and every task are retained.

Controls include:

- Identical frozen encoder codes before DSReg, with their own source-trained
  mechanism library and the same routing/optimization budget.
- Zero/one-call, dense linear, and constant predictors.
- Removing each library member followed by complete route selection again.
  Removing an unused operation should not harm a repeated-operation task.
- Same-size task support fitting from scratch, with the same 600-update,
  three-restart optimizer budget as source learning; no target queries select
  its weights. The dedicated reuse runner pins this matched budget.
- Shuffled source-outcome training, with source validation shuffled too.
- Fresh pixel-noise response, distribution/covariance checks, and hashes
  proving the image encoder, rotation, code arrays, and library remain frozen.

Factor recovery, dimension selection, source fitting, route choice, and new-task
error are reported separately. A successful factor score alone does not count
as reuse. A failing upstream representation does not justify replacing the
main learner with true factors. An explicitly labeled oracle-factor diagnostic
may be used to localize a failure, without counting as end-to-end success.

## Entry points and provenance

Preparation and image perception use `image_dsreg_mvp.py --phase prepare` and
`--phase perception`. The separate `run_frozen_image_reuse.py` executes the
matched-budget transfer stage; the older convenience reuse path in the main
file has a lower scratch budget and is not used for reported comparisons.
The data writer is `image_mvp_world.py`; public data are `observations.npz`.
Original experiment files and results are not overwritten.
