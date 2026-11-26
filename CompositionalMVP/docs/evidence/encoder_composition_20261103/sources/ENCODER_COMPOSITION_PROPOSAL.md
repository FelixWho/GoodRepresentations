# Training and testing reusable compounds in an image encoder

The encoder should represent both an image's parts and the compounds formed
from them. A compound's code should be usable as an input to the same learned
operation in another context, including a nesting pattern absent from training.
Recovering separate variables, sharing network weights, and predicting the
final answer are insufficient evidence on their own.

This proposal is a controlled image-based unit test of that claim. It combines
a constrained encoder with a loss that rewards transfer across observed source
layouts. It is not a general regularizer for an unrestricted JEPA encoder.
The constraints are substantial and explicit below. Predictive accuracy may be
lower than a flexible predictor's; the primary evidence concerns the encoder's
intermediate representations. This task authorizes documents and independent
review only, not implementation or experiments.

## The test in plain English

Give the model a complete image containing several unfamiliar symbols and
visible nested combinations of those symbols. Only the outcome of the whole
image is labeled. Do not supply the individual values, their locations, the
number of parts, the tree, or the meanings of the operation symbols.

The encoder must build a small code for each part and each compound. It has
two learned combination rules. Each rule receives two codes and produces one
code in the same format, so that its result can be combined again. The final
readout only names the root code; it cannot perform another calculation.

During training, fit the rules on some source layouts and score their use on a
different source layout. That error updates the visual encoder as well as the
rules. Compare with ordinary outcome prediction using exactly the same encoder.
After training, freeze everything. Test unseen arrangements and inspect the
compound codes themselves, using private generator information only for grading.

For example, a code representing the result of one visible combination must
work as the left input, right input, or nested input of a later combination.
It must not need a new meaning, a new rule, or a newly fitted readout each time.

## Why the earlier test cannot answer this question

The previous Gaussian-image experiment asked an encoder for coordinates and
then asked a downstream program to combine those coordinates. A perfectly
factorized encoder was sufficient. Its results support direct factor alignment
and downstream functional reuse, but do not establish reusable compound states
inside the encoder. See the [completed report](../../../../results/encoder_composition_20261103/sources/results/encoder_reuse_joint_20261103/REPORT.md)
and [representation interpretation](../../../../results/encoder_composition_20261103/sources/results/encoder_reuse_joint_20261103/secondary_interpretation_audit.json).

The new images contain observable compounds, so intermediate compound states
have something independently defined to represent. Changing the image world is
necessary for this particular assay. The proposed world is visual expression
learning, not physical dynamics or natural-image world modeling.

## Two separate questions

**Representation question:** Does the frozen image encoder contain semantically
faithful compound states that the same learned bodies actually reuse in unseen
contexts? This can succeed without beating another method's prediction score.

**Objective question:** Does the transfer loss produce more such structure than
ordinary prediction with the same constrained encoder? This requires the matched
control. If both learn equally good compositions, the result supports the
architecture plus supervision, with no evidence for an extra benefit from the
new objective. We will not call that an objective improvement.

The word encoder refers to an operational boundary: the complete image is
mapped, without a task query or target fitting, to an exposed hierarchy of
part and compound states. Higher nodes consume the actual lower-node states.
Calling this computation a decoder in another implementation would not
disqualify it. Moving the old task-conditioned predictor into an encoder class
would not qualify it. The states, their grounding, and their causal use decide.

## Image world and supplied assumptions

Use seven anonymous primitive glyphs and two anonymous operation glyphs.
The private generator assigns primitive values in \(\mathbb F_7\) and implements
\(S(a,b)=a+b\pmod 7\) and \(P(a,b)=ab\pmod 7\). An image is a fully parenthesized
binary expression rendered as pixels. The learner sees the image and one of
seven opaque outcome labels. It never sees the expression string or symbol IDs.
Every labeled image has at least three leaves: there are no labeled single
symbols or labeled two-symbol operations.

The finite field keeps closure exact without scale growth, a normalization
loophole, or a learned numerical decoder. Seven values permit exhaustive grading
of each learned operation's 49 input pairs. This is a deliberately small algebra,
not evidence about discovering continuous physics.

Supplied priors are a binary-expression grammar, a seven-state interface, two
operation bodies, local perception, and an easily separable visual layout. The
seven-state budget follows the observed outcome alphabet; it is not a supplied
number of variables. The number and identities of leaves differ across images
and are inferred from pixels. These priors do not provide a factor array, but
they make part localization much easier than in ordinary images. No claim of
unrestricted variable discovery is justified by this benchmark.

### Separate visual structure from value information

Render uint8 pixels on a four-pixel grid in a 24-pixel-high strip. Value glyphs
are \(8\times16\) microtextures. Each \(4\times4\) block has eight pixels of
intensity 64 and eight of intensity 192, hence integer sum 2,048. All seven
glyphs have the same coarse silhouette and different balanced patterns. Draw
each block's eight bright positions uniformly without replacement, rejecting
only an exactly duplicated complete glyph, independently for each renderer.
Nonblank glyphs have exactly four blank columns between them and four blank
columns before and after the expression. No layout choice depends on the
sampled primitive values. Train/test widths are variable; batch padding is
zero, never an encoding of sample identity or outcome.

The six coarse image rows have zero rows 0 and 5. In rows 1 through 4 the five
foreground templates are, in row order:

| Private rendering role | Four interior rows |
|---|---|
| Atom silhouette | \((11,11,11,11)\) |
| First operator | \((11,10,11,10)\) |
| Second operator | \((11,01,11,01)\) |
| Left delimiter | \((1,1,1,0)\) |
| Right delimiter | \((0,1,1,1)\) |

These are anonymous shapes, not typographic parentheses. A foreground coarse
cell expands to a \(4\times4\) pixel block. Non-value foreground blocks have
intensity 128 throughout, also sum 2,048; background blocks are zero. Every
glyph column has foreground somewhere, and the five full-height coarse arrays
are distinct. Keeping vertical placement is essential to distinguish delimiters.

Let \(L(x)\) be nonoverlapping \(4\times4\) **integer block sums**, computed
before any floating-point conversion or image normalization. Augmentation
chooses an independent random pairing of the 16 positions in each foreground
block and adds \(+r,-r\) to each pair, with integer \(r\) uniform on
\(\{0,\ldots,8\}\). Background stays zero. There is no clipping or overflow:
values stay between 56 and 200, and each foreground sum stays exactly 2,048.
Thus \(L(x)\) is bit-identical for every value assignment and every allowed
augmentation of a fixed layout. Its cells are exactly 0 or 2,048. The parser
and its hashes use these integers, not an approximate floating-point equality.
Augmentation changes no meaning. There is no next-step prediction or paired
intervention on an individual variable.

The structure reader sees only \(L(x)\). Only the local value reader sees the
high-resolution value pixels. Neither reader receives renderer coordinates,
private masks, symbol labels, or parse annotations. This artificial separation
is the central safeguard against a global controller calculating the answer
and hiding it in its choices. Generalizing beyond such a separation is future
work, not a conclusion available from this test.

### An implementable structure reader

Use a finite grammar-constrained visual parser, not an unspecified neural
parser. Trim external all-zero coarse columns to form a canonical layout hash;
retain original column offsets for all returned spans. Split at internal
all-zero coarse-column runs. Retain all six rows, absolute vertical placement,
and glyph width; do not vertically crop, rescale, or mirror. Group the resulting
arrays by exact equality over source images, sort their (width, row-major
integer array) tuples lexicographically, and require exactly five classes.
Enumerate assignments to atom, left delimiter, right delimiter, and two
operators. Maximize the number of complete source strings accepted by the
grammar; break ties lexicographically by the five assigned class indices in
that role order. No numerical clustering or outcome labels are used. Grammar:
\(E\to A\mid(E\,O\,E)\). No outcome labels enter this fit.

An atom span is its full nonblank-column interval. A compound span runs from
the start of its left delimiter to the end of its matching right delimiter,
including internal gaps. Use these same definitions in the independent grader.
If the five-class requirement or complete parsing fails, retain that failure;
do not substitute generator coordinates or grammar-role labels.

This deterministic front-end is part of the image encoder. It infers boundaries
and count from pixels; it does not learn arbitrary visual segmentation. The
main learned discovery problem is the meaning of anonymous value patterns and
their shared combination rules. The parser's chosen spans select raw value
patches internally. A local value reader cannot access a second primitive,
the sample index, batch statistics, absolute position, or ancestor context.
The operation gate depends solely on its local coarse operator template.
Freeze the parser before semantic training. Cache only pixel-derived outputs.

Invalid parses produce an explicit failure, counted as wrong, rather than an
oracle repair or an omitted test row. The full encoder must expose predicted
spans and its hierarchy so the grader can match them to visible subexpressions.
Parentheses define the primary hierarchy, even though arithmetic also permits
equivalent reassociations. A different valid arithmetic parse is reported
separately; failing this observed-hierarchy assay is not a universal proof that
the alternative computation is noncompositional.

## Encoder and information boundaries

The shared local value reader is a two-layer CNN with 16 channels per layer,
\(3\times3\) kernels, stride one, padding one, ReLU activations, and no batch
normalization. It sees the full 24-pixel height and inferred atom-column span
only. Flatten the final spatial array and use one linear seven-logit output;
retain within-glyph positions rather than pooling away distinguishing patterns.
Convert its uint8 patch to floating point by division by 255 only after the
structure reader has selected the patch. Its code is a hard ID in
\(\{1,\ldots,7\}\). No individual glyph has its own network or parameters.

Each body has a free logit table
\(\phi_k\in\mathbb R^{7\times7\times7}\). For two child IDs \(i,j\), the
parent is the argmax of row \(\phi_k[i,j,:]\). There are two bodies, each used
at every occurrence of its anonymous operator, at all positions and depths.
Constants, projections, arbitrary hashes, and the correct operations all lie
in this class. Addition and multiplication are not hardcoded.

Every forward edge carries only one of seven IDs, including during training
(an exact one-hot vector is an equivalent implementation of that ID).
Logits, probabilities, continuous residuals, parse confidence, raw pixels,
depth, and leaf arrays cannot cross a semantic edge. Each ID carries at most
\(\log_2 7\) bits, less than needed to preserve an arbitrary pair of independent
seven-valued children. Hard straight-through categorical estimators supply
surrogate gradients; the forward computation always remains discrete.

Concretely, let \(p(v)\) have forward value
\(e_{\arg\max v}\) and backward Jacobian
\(D\operatorname{softmax}(v)\), with the smallest ID winning ties. Compute
the parent's pre-quantization logits by

\[
v_{p,c}=\sum_{i,j}p(v_l)_i\,p(v_r)_j\,\phi_{k,i,j,c}.
\]

The forward contraction selects exactly one table row. The surrogate backward
path reaches both children. Implement higher derivatives of this stated
softmax surrogate for differentiation through the inner SGD steps; ordinary
integer indexing without this path would train the table but leave the visual
reader untouched. Require bit-exact one-hot forward values, not a near-one-hot
floating-point residual. This is a biased discrete-gradient estimator, not
proof that gradient descent optimizes the exact hard-state objective.

The root exposes the same hard ID. A fixed bijection maps the seven IDs to
the seven outcome classes; there is no trainable final head. For a finite
training likelihood, apply cross-entropy to the root body's pre-quantization
seven logits under this fixed mapping. Those logits are not exposed to another
node or the grader's semantic readout. Report hard-ID accuracy at evaluation.

The encoder returns the entire hierarchy, retaining leaves and internal nodes.
A root code alone would discard the rest of the scene and would not constitute
a useful general world representation. The hierarchy is the representation
tested here. No external mechanism library, support-set search, or nonlinear
probe is allowed to manufacture missing compound states after encoding.

## Practical training objective

Let \(\theta\) denote the local visual reader and \(\phi\) the two bodies.
Let \(\ell(\theta,\phi;D)\) be mean root cross-entropy on a set of labeled
images, with classes weighted inversely to their *training* frequencies within
each source layout. The parser and fixed output mapping have no semantic
training parameters. All images in this loss are complete raw images.

Group source images by their pooled structural image \(L(x)\), using a canonical
array hash. This reveals only observable layout, not private values or trees.
Each training episode withholds one such source group. Draw query images \(Q\)
from it and support images \(B_1,\ldots,B_4\) from the other seven groups.
Starting at \(\phi^{(0)}=\phi\), take four inner SGD steps:

\[
\phi^{(t+1)}=\phi^{(t)}-0.1\nabla_{\phi^{(t)}}
\ell(\theta,\phi^{(t)};B_{t+1}),\qquad t=0,\ldots,3.
\]

The visual-reader weights remain numerically fixed in these four steps,
but their influence on the steps is differentiated. The reuse loss is

\[
\mathcal L_{\rm reuse}(\theta,\phi)
=\ell(\theta,\phi^{(4)}(\theta,\phi);Q).
\]

This asks whether bodies fitted on other observed layouts work with the
encoder's codes in the withheld layout. Backpropagate through all four updates,
including the dependence on \(\theta\); do not substitute a first-order
approximation or detach the image codes. The outer objective is

\[
\mathcal L=\tfrac12\ell(\theta,\phi;B_1\cup\cdots\cup B_4\cup Q)
+\tfrac12\mathcal L_{\rm reuse}(\theta,\phi).
\]

The first term teaches one all-source body initialization; the second directly
trains the visual code for transfer across contexts. Both train bodies inside
the encoder. Inner fitting is source-only and temporary: different episodes
have different fitted bodies. It does not itself establish one frozen library.
Only the final frozen encoder's zero-adaptation tests can establish that.

This objective is outcome supervision plus a transfer constraint, not a bit-cost
criterion, an independence penalty, or a proof of unique compositional minima.
The hard local interface and shared recursion are architectural priors. Without
them, a flexible encoder could precompute whole-image answers. A loss that
compares a parent with the very same body used to create it would be an
identity, and is deliberately not offered as evidence or as a new objective.

### Fixed initial implementation budget

Use three independent renderer codebooks, seeds 911, 912, 913, and learner seeds
17, 29, 43 for every condition. Glyph-pattern assignment is fixed independently
of semantics before any learning. Initialize convolutions with Kaiming-normal
weights, the final linear layer with Xavier-normal weights, all CNN biases
zero, and each body logit independently from \(\mathcal N(0,0.1^2)\), using
the learner seed. Tables must not start at a symmetric zero initialization.
Use Adam with learning rate \(10^{-3}\),
1,000 ordinary root-loss warmup updates, then 3,000 outer updates. Each inner
support batch and query batch has 64 examples; cycle withheld source groups
uniformly. Use straight-through softmax backward temperature 1 throughout.
Clip outer gradient norm to 5. No target-informed initialization or tuning.

Finally take 250 ordinary all-source joint updates of \(\theta,\phi\), batch
320, with the same Adam settings, to obtain one deployed encoder. All
conditions use this phase. Freeze its parser, reader, and bodies permanently.
Grade the fixed final checkpoint, not the best target score. Also retain the
pre-final-phase checkpoint as a source-training diagnostic, never as an
alternative selected after target grading. These budgets are a starting
optimization protocol, not a guarantee of convergence.

## Training layouts and withheld compositions

The generator privately uses these eight source layouts; only their rendered
images reach the learner. Letters below mean independently sampled leaf values,
not persistent named variables or supplied slots.

| Source layout | Number of leaves |
|---|---:|
| \(S(P(a,b),c)\) | 3 |
| \(P(S(a,b),c)\) | 3 |
| \(S(P(a,b),P(c,d))\) | 4 |
| \(P(S(a,b),S(c,d))\) | 4 |
| \(S(P(S(a,b),c),d)\) | 4 |
| \(P(S(P(a,b),c),d)\) | 4 |
| \(S(P(S(a,b),c),P(d,e))\) | 5 |
| \(P(S(P(a,b),c),S(d,e))\) | 5 |

All source parent-child operation pairs alternate. Heldout tests separately
measure: adjacent \(S/S\), adjacent \(P/P\), new mixed-operation tree shapes
at three to five leaves, and depth/size transfer at six to eight leaves. Thus
the same-body nesting pattern is absent from every training image, while both
bodies and all primitive meanings are familiar. Include left and right reuse
and balanced/unbalanced trees, rather than averaging everything into one score.

For the three-leaf sources use all 343 assignments; for four-leaf sources use
1,024 distinct assignments each; for five-leaf sources use 4,096 each, sampled
uniformly without replacement with data seed 20261103 plus renderer index.
Fresh balanced nuisance is drawn on every presentation. Retain 256 fresh
source validation images per layout; for three-leaf layouts they test new
nuisance only, since all semantic assignments have been trained. For four/five
leaves, choose validation assignments outside the training set. The validation
set diagnoses optimization and is never used to select target results.

Before implementation, the generator must record a deterministic complete
list of target tree/operator patterns using seed 20261130. Enumerate all
ordered binary trees with three to five leaves and two operation labels;
remove source patterns, and partition by whether an adjacent identical pair
occurs. Use all remaining patterns, 128 independent uniform value assignments
per pattern. Separately sample 64 distinct patterns at each of six, seven,
eight leaves, balanced by root operation, with 128 assignments per pattern.
There are no same-image support/query pools and no target weight fitting.
Report classes and structural strata separately so product-zero frequencies
cannot conceal failure. New nuisance on source layouts is a secondary IID test.

Semantic assignments may reappear across different expression shapes: this is
intentional recombination of familiar meanings. Full target expression shapes
do not enter semantic training, parser fitting, or source checkpoint selection.
Test-only generator values, symbol IDs, spans, and trees live behind a separate
grader interface. Learners receive no label other than source root outcomes.

## Controls and what each can establish

Run three matched learned conditions. Share parser, initial weights, source
images, root labels, batch schedule, and final fitting phase within a seed.

| Condition | Training difference | Interpretation |
|---|---|---|
| Transfer loss | The two-term objective above | Candidate architecture plus objective |
| Ordinary prediction | Root loss only, mean over the same five batches, one outer update | Tests whether transfer adds anything beyond architecture and ordinary outcome supervision |
| Transfer gradient blocked to visual reader | Same numerical forward objective, but stop all reuse-term paths to \(\theta\), including inner-update dependence; ordinary root gradient remains | Tests the incremental pressure of the reuse term on visual perception |

Log image exposures, forward/backward calls, optimizer steps, and elapsed
compute. Equal data access is required; differentiated inner optimization costs
more, so do not claim compute-matched superiority. Weight-sharing itself is
identical across all three. If they all pass, do not credit the extra loss.

Before deployment, audit the actual reuse-only backward/update path in a
training episode: record nonzero gradients and parameter changes in the local
CNN and used tables under the actual optimizer, then verify they disappear
under the corresponding detach. With ordinary root loss disabled for this
audit, a readout gradient cannot masquerade as reuse training. Count visited
table rows and which contexts use each body. This is a future implementation
requirement, not a check performed during proposal writing.

Two analytic controls calibrate the assay: perfect primitive codes with an
external arithmetic solver, and a perfect root-answer cache. They can predict
well; neither supplies the existing reusable internal compound states this
assay requires. They are not deliberately weakened performance baselines.
A flexible whole-image predictor may be added as a secondary accuracy reference
after its capacity/budget is fixed, but its internal structure cannot be
declared absent merely because this probe does not expose it.

Do not apply DSReg automatically. Its Gaussian identification setting is not
this discrete grammar. Perfect primitive recovery is measured here but is only
one component of the representation, never the compositionality verdict.

## Direct tests of the frozen representation

### One meaning for a code across all contexts

After all weights are frozen, let the grader match predicted spans to private
visible subexpressions by exact interval equality. Use training-image nodes
only to fit **one global bijection** \(\pi\) from seven code IDs to seven
semantic values, using a class-balanced assignment objective. Enumerate the
5,040 bijections with lexicographic tie-breaking. Use equal weight for leaves
and compounds and for each semantic value. Freeze \(\pi\).

Use this same mapping for every operator, depth, node size, position, and test
layout. No per-depth mapping, nonlinear probe, target calibration, or separate
leaf/compound meanings. The fixed output naming of root states must agree
with this global mapping. Independently report leaf recovery, compound recovery,
root outcomes, and context/depth strata. Missing or mismatched nodes count as
wrong; do not score only well-parsed images. Semantic accuracy is macro-averaged
over the seven values within each stratum, with counts reported. Denominators
come from every generator-defined node in the fixed target corpus, not only
nodes the model returns. An absent semantic class or fewer than 32 nodes of a
class in an ordinary primary stratum is insufficient coverage and cannot pass;
no class may silently disappear from the macro average. Oracle-sensitive
necessity subsets use the explicit eligible-class rule below, because some
values cannot change under a particular replacement.

For novelty strata, mark each parent node with an \(S/S\) edge when it has an
\(S\) child and is itself \(S\), and analogously for \(P/P\). Score the
**parent's compound state**, counting a node once in each applicable stratum,
not its already-familiar children. Separate three-to-five-leaf images from
six-, seven-, and eight-leaf images. Also score root compounds separately for
each of those three larger sizes. These are primary gates, not just plots.

A globally permuted code system is valid; it need not use factor axes or
human-readable numbers. This criterion tests a common semantic interface, not
disentanglement. It is deliberately stricter than allowing a different code
language at each depth.

### Grade operations against semantics, not against themselves

For each learned body, enumerate all 49 hard input pairs. Under \(\pi\), compare
its hard output with private \(S\) or \(P\); allow one global swap of the two
anonymous body names. The swap is fitted on source nodes only and must also
agree with the operator gate. Do not fit a separate swap by layout or depth.
Report each truth table's accuracy, including rows rare under product-heavy
training. Testing \(z_{p}=M_k(z_l,z_r)\) alone would be tautological.

Require observed use of a correct body on both primitive and already-composed
inputs, in multiple positions and novel nesting patterns. A table that is
correct but never used is not evidence that the encoder reuses it.

### Transfer existing compound states without retraining

After normal encoding, collect existing compound states and parent contexts
from the fixed heldout corpus. Define each receiving context from the private
visible tree, so a missing predicted state remains a wrong case. For each body,
each post-replacement semantic child-value pair, and each designated donor port,
insert one existing compound state from another image into that port. Leave
the sibling and all other states unchanged, and recompute the receiving parent
and its ancestor chain with the deployed frozen bodies. No fitting is allowed.

Stratify by receiving-image size (three-to-five, six, seven, eight leaves), by
whether the compound donor's root uses the same body as the receiving parent
or the other body, and by same-value versus different-value replacement.
Within each cell, sort eligible (receiver image index, parent interval, donor
image index, donor interval) tuples and take the first eight with distinct
receiver/donor image pairs. The desired pair refers to the new values at the
two receiving ports. Require eight triples per cell; absent cells are
insufficient coverage, never a successful score. This uses generator labels
only in the frozen grader. Primitive-donor replacements are secondary controls.

Score two endpoints separately. **Immediate-parent accuracy** compares the
new parent code with the independent true operation on the new child values.
**Propagated-root accuracy** compares the new root code with private evaluation
of the entire receiving tree with that one child value changed. Each endpoint
is class-balanced over its own seven true outcomes. Same-value replacement
should preserve meaning; different-value replacement should follow the true
operation, including legitimate zero-induced insensitivity. Additionally score
different-value cases whose *oracle root* changes, pooled over eligible pairs;
do not demand sensitivity in mathematically insensitive cells. This sensitive
subset is defined without inspecting model predictions.

These are interventions on the model's internal states, not controlled
interventions on the world and not training supervision. No inverse image
rendering is needed, so off-manifold pixel hybrids cannot create a spurious
win. With an exact seven-state algebra some tests are logically related to
the full truth tables; they audit actual execution and transfer, not independent
statistical replications of the same evidence.

### Show that the computation is necessary

For each body independently, choose one replacement among seven constant IDs,
left projection, and right projection by minimum class-weighted *hard root
error* on source images. Break ties in constant-ID order, then left, then right.
Replace every occurrence of that body, without retraining anything else.

Map that source-chosen replacement into semantics with the frozen \(\pi\).
Independently evaluate each private target subtree with the corresponding true
operation replaced everywhere by this semantic constant/projection. A target
compound node is sensitive exactly when its original and replaced oracle
values differ. Define this subset without consulting the learned model's
target predictions or errors. Compare the original and ablated model on the
same nodes, macro-averaged by original semantic value. Report same-size and
six-to-eight-leaf subsets separately. The structure reader cannot reroute
according to values. An unused or unnecessary body fails the reuse claim even
if the nominal architecture contains two tables.

For this necessity score only, determine eligible original-value classes from
the independent algebra and target patterns, not from the model's errors or
just the sampled occurrences. At each leaf, the possible (original, replaced)
value pairs are \(\{(v,v):v\in\mathbb F_7\}\). Propagate sets of pairs
bottom-up through each target tree, evaluating the original operation in the
first component and the fixed substituted operation in the second. Each node
has at most 49 possible pairs, so this finite reachability calculation needs
no exhaustive enumeration of all image assignments. A value \(v\) is eligible
in a stratum if some relevant compound has a reachable pair \((v,w)\) with
\(v\ne w\). For example, a constant-zero replacement may leave some zero
classes algebraically ineligible.

Macro-average the accuracy decline over exactly the oracle-eligible original
classes, and publish eligibility and actual sensitive-node counts for all seven.
Every eligible class still needs at least 32 sampled sensitive nodes; a rare
eligible class cannot be dropped. Ineligible classes neither fail nor inflate
this difference score. No eligible classes means the necessity gate is
unestablished, not a pass. This eligibility exception does not weaken the
seven-class gates for unmodified compound semantics or full truth tables.

## Shortcut checks before any positive claim

| Candidate solution or loophole | Why it cannot count as positive evidence |
|---|---|
| Constant codes | Root labels and macro semantic grading require all seven meanings; constants fail both. Optimizer collapse remains a possible empirical failure. |
| Perfectly separate leaf variables | Leaf recovery can pass while missing compound states fail the direct test. An external solver's success does not repair their absence. |
| Whole-image answer cache | Root accuracy is secondary. Local ports and value-blind structure close its allowed implementation route; intermediate semantic tests independently reject a root-only representation. |
| Shared random/hash algebra | Sharing and closure are insufficient; the independent semantic tables and withheld compositions must pass. |
| Body ignores one input | Projections are explicitly allowed competitors, then rejected by all-pair semantics and donor tests with sensitive contexts. |
| One-factor powers such as \((s,s^2,s^4)\) | Several code coordinates or products do not prove several variables. Distinct observed subexpressions and private two-input truth tables supply the actual grading standard. |
| Scaled continuous codes or confidence channels | Semantic forward edges are integer IDs only; root logits end at the loss. No floating-point side channel crosses nodes. |
| Controller solves task or encodes values in wiring | Layout input is analytically invariant to every value assignment; no value-reader feature or confidence reaches parser or operator gate. Audit the computational graph. |
| Root outcome supplied to encoder | Root outcomes are used only as source loss targets, never as inputs, routing hints, filenames, augmentation seeds, or batch-normalization state. |
| Depth-specific code languages | One global semantic mapping and frozen cross-depth donor tests reject this for the specified shared-interface hypothesis. Report it separately as a potentially valid broader form of composition. |
| Novel probe performs missing computation | Only existing hard states and a seven-ID permutation are graded. No new learned nonlinear readout is fitted. |
| Outcome-preserving but different parse | Report semantic equivalence and observed-span failure separately; do not silently change the primary hierarchy or call all such solutions noncompositional. |
| Target adaptation or best-checkpoint selection | No target updates, body fitting, parser fitting, or checkpoint choice. Target information is grader-only after the final freeze. |

There is a useful explicit counterexample to root prediction as proof. With
depth-dependent permutations \(T_d\), encode a value as \(T_d(v)\) and use
\(M_{k,d}(u,v)=T_d(F_k(T_{d+1}^{-1}u,T_{d+1}^{-1}v))\). All root predictions
can be exact, and every depth individually decodable, while the same ID has
different meanings and no common body works across depths. The global mapping
and transplant assays distinguish this from the narrower shared-interface
target. Conversely, one global permutation of every code and conjugation of
every body must leave all verdicts unchanged **when the fixed root naming map
is transported too**. This is a grading-invariance reference, not a permission
to change the deployed readout using test labels.

## Success, partial results, and failure

For each renderer/learner seed, require all of the following for the primary
representation claim:

1. Under the one fixed global mapping, at least 95% class-balanced leaf and
   90% compound accuracy separately on same-size unseen shapes and each of
   six, seven, and eight leaves. Additionally, at least 90% compound accuracy
   at **novel \(S/S\) parents and novel \(P/P\) parents**, separately in the
   same-size set and each larger size, and at least 80% root-compound accuracy
   at each of six, seven, and eight leaves. Report every depth as well; familiar
   shallow nodes cannot replace these novelty gates.
2. At least 47 of 49 correct rows for **each** semantic body; no operation may
   be hidden by averaging it with the other.
3. In the donor assay, at least 90% immediate-parent accuracy separately for
   each receiving body, donor port, and same-/other-body donor stratum, at
   each receiving-size stratum. All 49 pairs and both replacement modes must
   have the specified coverage. Propagated-root accuracy must reach 80% at
   each receiving size and port, both overall and on the oracle-root-sensitive
   different-value subset; these are distinct scores from parent accuracy.
4. Replacing either body causes at least a 20-percentage-point decline in
   compound accuracy on its oracle-defined sensitive nodes, separately in
   same-size and larger-image sets, and
   traces show repeated use of that body on actual compound inputs.
5. No supervision leak, continuous port, value-aware route, target fitting,
   parser-row filtering, or missing gradient path identified by audit.

These are finite empirical tolerances, not a theorem. Report root accuracy
alongside structural scores for every run and condition; it need not surpass
ordinary prediction or a flexible model. However, a model failing the compound
semantics cannot claim compositionality by accepting lower accuracy.

Call a condition robustly positive if at least eight of nine runs pass all
gates, with at least two of three passes in each renderer. Publish every run,
not only successes. A positive on fewer runs is reported as limited evidence
with its exact frequency. A win for the proposed loss additionally requires
more passing paired runs than both controls and a positive paired median
change in heldout compound and donor accuracy; report all paired differences.
Nine runs support a small controlled result, not a broad statistical claim.
Equal structural scores imply no detected incremental objective benefit.

If source root learning or parsing fails, report that this implementation did
not test transfer successfully; do not infer that reusable representations are
impossible. If source fits but heldout compound semantics fail, report failure
of the proposed training recipe at its fixed budget. Saturation diagnostics
and longer training would require a new explicitly described follow-up,
never quiet target-informed changes to this protocol.

Before any learned run, a future implementation must pass an analytic-reference
assay: perfect symbolic encoder passes; factor-only representation and root cache
fail compound criteria despite correct predictions; random/projection bodies
fail semantics; global recoding preserves results; depth-dependent recoding is
distinguished. Keep all oracle reference code/data separate from the learner.
References validate the grader, not perception or optimization. A code review
must separately verify the pixel-only parser and reuse-to-CNN gradient path.

## Relation to existing work and limit of the claim

[Elmoznino, Jiralerspong, Bengio and Lajoie](https://arxiv.org/html/2410.14817v3)
connect representational compositionality to expressive representations with
simple semantics over recombinable symbolic parts. Their Appendix F discusses
both regularization and task constraints. This proposal takes inspiration from
shared semantics, but neither estimates their full complexity measure nor
inherits a guarantee that our transfer loss identifies composition.

[ListOps](https://aclanthology.org/N18-4013/) is a relevant diagnostic precedent
for testing latent tree computation on synthetic nested expressions. The
proposed input is pixels with unknown glyph meanings, and the central assay
inspects intermediate semantic reuse rather than only expression accuracy.

[Mittal, Bengio and Lajoie](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b8d1d741f137d9b6ac4f3c1683791e4a-Abstract-Conference.html)
evaluate modular architectures on known modular distributions and emphasize
optimization and evaluation difficulties. Accordingly, modular architecture
alone is not a positive result here.

The strongest permitted conclusion is: under an explicit local binary grammar
and finite-state interface, an image encoder learned semantically reusable
compound states without part-value labels or world interventions, and those
states worked in unseen combinations. Whether the transfer objective adds
anything over ordinary training is a separate measured conclusion. Neither
result establishes discovery of mechanisms from unstructured natural images,
a general-purpose world model, or a universal escape from entangled solutions.
