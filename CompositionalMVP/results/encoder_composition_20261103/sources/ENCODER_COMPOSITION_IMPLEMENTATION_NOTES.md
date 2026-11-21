# Implementation of the approved encoder composition protocol

The user authorized implementation, an independent code/gradient audit, and
experiments after that audit. The [approved proposal](ENCODER_COMPOSITION_PROPOSAL.md)
has SHA-256 `38b496c2ac874202894d4e87a3c1d690ea7527d93c9795493d60b836742ea6f3`.
It is preserved unchanged. These notes fix implementation details left open
by that protocol; they do not introduce a new scientific condition or a new
target-selected budget.

## Files and information boundaries

- `composition_world.py` is the private generator. It writes the pinned
  `composition_patterns.json`, public image/outcome files, and separate private
  values/trees for grading. The source-only worker never imports this module.
- `composition_core.py` contains the integer image parser, one shared local
  CNN, hard categorical states, two learned tables, source batches, and losses.
  It contains no true operations, glyph meanings, generator masks, or target
  labels. The grammar/finite-state budget are explicit supplied priors.
- `composition_train.py` reads only `public_source.npz`. Its checkpoint includes
  the pixel-fitted parser, CNN, tables, fixed source schedule, optimizer/RNG,
  hashes, and runtime gradient audits. It never opens target/private files.
- `composition_grade.py` runs after the final freeze. Only it receives the
  private semantic states and trees, fits the global source-only permutation,
  and performs semantic, donor, table, and necessity grading.
- `composition_experiment.py` requires independent acceptance and complete
  reference checks before launching all 27 jobs. Workers execute immutable
  campaign source snapshots. Changing accepted code or data invalidates reuse
  of a checkpoint/result instead of silently mixing versions.

## Dataset and fixed budgets

Each of the three renderer seeds has 12,974 source expressions, 2,048 source
validation images, and 58,368 target images from 456 patterns. The target list
was pinned before any learner training. It contains 6, 36, and 222 withheld
patterns at three, four, and five leaves, plus 64 each at six, seven, and eight
leaves. The latter have 32 patterns per root operation. All source operation
edges alternate; target same-operation nesting is absent from training.

Run renderer seeds 911, 912, 913 × initialization seeds 17, 29, 43 × transfer,
ordinary prediction, and transfer-gradient-blocked conditions. Every job uses
1,000 warmup, 3,000 main, and 250 final updates with Adam at 0.001 and gradient
norm clipping at 5. The last checkpoint is mandatory. No source validation or
target score selects a checkpoint or initialization.

For a main episode, cycle the query layout through the eight pixel-derived
hash groups. Each of four support batches chooses one of the other seven
layouts uniformly and draws 64 images with replacement. Query size is 64.
The ordinary control uses exactly these five batches. Warmup cycles layouts
with batch size 64; each final update uses 40 images from each of the eight
layouts, totaling 320. Each job therefore has 1,104,000 image presentations
and 4,250 outer optimizer updates. Additional temporary rule fitting costs are
logged separately, without claiming matched compute.

## Exact image parsing and cached computation

The encoder initially loads whole uint8 source images, computes exact integer
block sums, fits five anonymous pixel equality classes and grammar roles, and
obtains its own spans. Source array grouping is verified by the pixel sums;
canonical hashes determine the learner's group ordering. No provided group
index supplies a semantic variable or tree.

Pixel-derived local patches and parsed layouts may then be cached, as permitted
by the proposal. Fresh per-block noise on these patches is exactly the marginal
of full-image noise: independently sampled operator noise is invisible to the
integer structure view and is never read by the local CNN. Inference still
accepts a complete image, obtains pixel-derived spans, and returns the complete
hierarchy. Invalid/missing spans remain wrong in the grading denominator.

Within a main episode, all five batches share one CNN forward graph. The inner
optimizer changes only the two tables; it does not numerically change CNN
weights. Reusing this graph is algebraically identical to recomputing the same
CNN on the same pixels, including dependence through the inner steps. This
optimization changes neither the hard forward states nor their derivatives.

The CNN is exactly two 16-channel, 3×3 padded convolutions with ReLU and a
flattened linear seven-logit output. A leaf reader sees only its inferred
24×8 patch. Tables have shape 2×7×7×7. There is no learned final readout.

## Gradient estimator and audit

`HardState` returns an exact one-hot vector in forward and the softmax Jacobian
in backward, retaining the saved logits for higher derivatives. The two one-hot
child states contract with a table to select exactly one row. Soft confidence
does not cross a forward semantic edge. Root logits terminate at cross-entropy;
only a hard root ID is exposed to semantic grading.

All four SGD table updates use learning rate 0.1 and `create_graph=True`.
Visual features are detached in both support and query only in the blocked
reuse path. Its ordinary source-prediction path remains active. Independent
tests check higher derivatives and show that even with query features detached,
the support-update route still reaches the CNN.

The independent implementation audit tests an actual reuse-only Adam step and
all visual parameter blocks. Runtime repeats this check on clones at the first,
middle, and last main episodes, after warmup, saving each gradient and update.
Fresh Adam moments ensure that a blocked parameter cannot move from momentum
alone. These diagnostic updates never modify the deployed model or RNG/data
schedule. Main optimizer and inner-gradient counters are logged separately
from diagnostic work.

A control's structural verdict does not depend on whether an unused
counterfactual reuse objective has a nonzero gradient at its trained weights.
Likewise zero gradients at an optimum are not automatically a broken graph.
Actual visual-update evidence in passing transfer runs is required for any
incremental-objective attribution; the semantic gates themselves stay common.

## Grading and calibration

All predicted node IDs are saved. Fit one global bijection on source nodes
only, with equal leaf/compound and semantic-class weight. Fit one anonymous
operator swap from source parser occurrences only. No readout is trained on
targets. Every forward table row, novel same-body parent, larger root, and
frozen donor context is graded against private independent semantics.

The donor test has 3,136 predetermined cells with eight lexicographically
selected distinct image pairs per cell, or 25,088 cases per renderer/run.
It separately grades the immediate parent and propagated root, including
oracle-root-sensitive changes. Selection never consults model correctness.
Recomputation uses the deployed inferred graph, not an oracle repair.

Necessity chooses a constant/projection by source root outcome error only.
The same replacement defines target-sensitive nodes under the private algebra.
Exact pair-set reachability identifies algebraically eligible original-value
classes; rare eligible classes are coverage failures, never silently dropped.

Before learned jobs, the full actual-corpus reference assay must accept the
symbolic encoder and its global recoding (with root naming transported), and
reject leaf-only/external-solver, root-cache, random, projection, and
depth-dependent-code references. These are grader calibration, not learned
results. The independent auditor separately replays references and later
checks campaign outputs.

## Reproduction

Use the repository environment `.venv/bin/python`. Generate each world's data
with `composition_world.py`, then run `composition_grade.py --references` for
each world. The campaign command is:

```sh
.venv/bin/python CompositionalMVP/composition_experiment.py \
  --root CompositionalMVP/results/encoder_composition_20261103 --workers 4
```

It refuses to train unless current source hashes match the independent audit
and all reference identities match the current grader and data. CPU workers
use one PyTorch thread each. Resumption validates source, implementation,
proposal, configuration, and final artifact hashes. No extra training,
temperature schedule, oracle initialization, teacher, DSReg stage, or target
adaptation is added if optimization fails.
