# Review of the shared program encoder proposal

Reviewed revision: 2 of `SHARED_PROGRAM_ENCODER_PROPOSAL.md`, SHA-256 `b3304d5887dd6aaf1ac75dfaa5472d0b679ac1c0cb12d7b5943a0a2a3b98d92f`. This is a separate-agent conceptual and protocol review. No implementation, training, evaluation jobs or numerical experiments were run.

## Verdict

**Revise before acceptance.** The core method is now concrete and scientifically defensible as a falsifiable structural hypothesis. The discrete execution-only interface, dataset-shared variable-arity templates, hard explanation cost and explicit surviving entangled-codec counterexample distinguish it from the earlier unrestricted reader. Four remaining specifications affect whether the procedure can actually be executed and whether its controls and composition endpoint mean what is claimed.

This review does not require a guarantee of unsupervised semantic identification. It also does not require the future optimizer schedule or numerical confidence thresholds to be selected now. Those may be frozen in the execution manifest before any experiments. It does require the method and the logical scope of its evaluation to be unambiguous.

## The hard-objective correction is sound

Replacing revision 1's marginalized free energy with

\[
\mathcal J=\frac1N\sum_i[d_i(p_i)+\lambda\ell(p_i)]
+\frac{\lambda}{N}\ell(\mathcal T)
\]

fixes the mismatch with a single fixed-length deployed description. Under a marginalized objective, many descriptions that execute to the same state can contribute posterior entropy and offset a longer description's prior cost. That is legitimate marginal modeling, but it is not the proposed hard code budget. Revision 2 correctly removes that reward, selects complete joint explanations, uses a deterministic tie rule, and distinguishes search quality from greedy-reader quality.

Variable arity makes the per-image cost nonconstant. The numerical library cost is correctly described as fixed capacity rather than an adaptive complexity regularizer. The two-argument versus three-argument example is a valid comparison between those particular encodings, with the stated qualification that a whole-scene atom or entangled codec might still win.

## Required revisions

### 1 Specify what happens when template arity or argument order changes

The proposal says to re-execute and rescore candidates after a graph edit, but an old description can become invalid when its template changes arity. A previous argument list has the wrong length, and an argument deletion or renumbering can change the meaning of every retained target. Merely rescoring is not a complete procedure.

Define a deterministic policy. A simple acceptable choice is to keep stable template IDs, discard cached descriptions for an edited template whenever its argument signature changes, retain descriptions for unaffected templates, and generate new descriptions with the revised signature. Specify whether rewiring with unchanged signatures preserves argument assignments. Use a parser with a fixed maximum argument capacity so edits do not silently resize or reinitialize learned output layers. Describe source-validation candidate initialization as well; graph candidates must not receive an unspecified incumbent cache advantage.

### 2 Make the image reader and graph-selection endpoint definite

The reader currently “may be autoregressive.” Choose one joint distribution for the method. An autoregressive template-then-arguments parser is suitable: its training loss is teacher-forced joint-program cross entropy, and greedy deployment selects the template and each argument using its own earlier selections. An independently factorized alternative would be a different inference approximation and could emit combinations absent from all retained joint explanations.

Graph selection currently refers to a reconstruction/rate criterion with a fixed inference budget, while deployment uses the reader's greedy program. State whether the selection score uses searched explanations or greedy reader outputs. Either is coherent if labelled, but they are different choices with different consequences. Use the training-set size \(N\), rather than silently substituting a validation subset size, when amortizing the global graph cost. Keep searched and greedy scores separate in all cases.

### 3 Define the no-rate control by an equation

“Argument-rate pressure removed” leaves unspecified whether the global graph-size penalty remains, how descriptions are ranked in inference, and which score selects graph proposals. Introduce separate argument and graph coefficients or write the ablated objective explicitly. For an argument-only ablation, one coherent definition is

\[
\mathcal J_{\mathrm{no\ argument\ rate}}
=\frac1N\sum_i d_i(p_i)+\frac{\lambda}{N}\ell(\mathcal T),
\]

with candidate assignment ranking based on distortion alone and the global graph penalty retained during graph selection. Removing both penalties is also a valid control, but it should be named accordingly. The parser, capacities and search allowance should otherwise be held fixed. The same distinction must apply to source-only model selection.

### 4 Make donor insertion and coverage well defined for a DAG

The present motif description does not explicitly require four distinct operand locations. Different calls can reuse the same argument reference, making four independent donor assignments incompatible. It also does not say how to handle a donor whose naturally selected template lacks a calibrated operand, or how fan-out is recomputed after replacement.

Specify four distinct replaceable operand nodes, with no operand an ancestor of another. The two lower calls must consume the corresponding disjoint operand pairs, and their actual outputs must feed the upper call. Replace the selected states, freeze the receiver program and routing, and recompute **all affected descendants**, including fan-out, in topological order. Keep unrelated cached states fixed. Donor encodings must use their own normal greedy programs. Do not resample donors until they happen to choose a supported template; unsupported donor or receiver mappings must contribute to failed coverage.

The draft also correctly says that literal arguments need not be physical primitives, but the proposed assay appears to require each physical primitive to be recoverable from one literal argument. Resolve this explicitly. Prefer allowing operand states to be actual computed nodes as well as argument nodes, with the bounded source-only selector frozen before evaluation. Alternatively, retain the literal-argument assay but state that it tests that narrower representational form and that a missing motif does not disprove every composition the method could learn. A semantic success claim must retain all receiver and donor coverage failures rather than condition silently on favorable templates.

## Recommended strengthening

Add the already discussed positive fixture with a bounded invertible linear change of coordinates applied consistently to states, operations and probes/head. It should retain composition success despite losing axis alignment. Verify that the transformed fixture still obeys the stated state and coefficient bounds; arbitrary rotations do not automatically preserve L1 constraints. Whole-scene/code-ID and precomputed-answer fixtures should fail the actual-consumer tests even when their reconstruction is good.

Before any future execution, include an audit showing that changing the quality or cost of candidate explanations can change the selected hard programs and hence the actual reader update from the same initial reader state. A target-frozen control should retain the same reader gradient under those changes; its cross-entropy gradient need not be zero. A reader-frozen control should have zero reader parameter updates. Do not describe these ordinary cross-entropy gradients as reconstruction gradients through discrete choices. This verifies the claimed training path, not semantic discovery.

The fixed eight-bit atom code also has a concrete block-quantization competitor: a 256-entry dictionary can encode a pair of four-bit factors in one eight-bit atom, whereas transmitting two separate eight-bit atom IDs costs sixteen bits. A matched block/vector-quantized control is therefore important. A predeclared additional motif with inputs \(A=a_1a_2\), \(B=a_3a_4\), \(C_1=a_5a_6\), \(C_2=a_7a_8\), lower outputs \(P=AB\), \(C=C_1C_2\), and upper output \(G=PC\) would allow a legitimate finding of composition between coarse blocks. It would not establish recovery of individual scalar primitives or formation of the within-pair products. Fix all such granularities before training, report every motif, and apply the declared multiplicity policy. This is a useful strengthening rather than permission to pick a favorable granularity after seeing outcomes.

## Remaining scientific risks are appropriately acknowledged

The fixed dictionary can still store joint configurations. Small programs can still implement entangled codes. A finite candidate search can fail to find coordinated assignments; global graph search adds another optimization problem. Directly bounded dictionary values remove the particular tanh pathway, but do not prove that projected operator optimization or categorical inference will be stable. These are limitations to measure, not reasons to claim the proposal is already ineffective.

After the four required revisions, this would be an acceptable proposal for a small, separately authorized feasibility study. Acceptance would mean the training pressure, deployed interface and falsification tests are coherent. It would not establish that the proposed learner discovers reusable semantic computations from arbitrary unpaired images.
