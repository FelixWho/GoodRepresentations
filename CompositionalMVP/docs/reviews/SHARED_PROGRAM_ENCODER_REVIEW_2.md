# Second review of the shared program encoder proposal

Reviewed revision: 3 of `SHARED_PROGRAM_ENCODER_PROPOSAL.md`, SHA-256 `ae1e936f50db8331c3ec3779fbe6f0ed31bb7ca435a01f68da18beea23413fcf`. I read the complete draft, verified its subsequent prior-terminology correction, and compared it with the four required revisions and recommended strengthening in `SHARED_PROGRAM_ENCODER_REVIEW_1.md`. This is a separate-agent methodological review. No implementation, experiment, training job or numerical evaluation was performed.

## Verdict

**Approved at the proposal stage: no remaining blocking methodological issues.** The method, its actual deployed encoder, its learning procedure, its principal controls and the scope of its composition claim are now coherent. It is a falsifiable structural hypothesis suitable for a small, separately authorized feasibility study. This verdict does not authorize execution, establish that the learner will succeed, or supply a guarantee of unsupervised semantic identification.

The proposal has an explicit source of pressure: an image can supply fewer discrete arguments when shared computation produces information that would otherwise require additional arguments. The hard argument cost is nonconstant because template arities can differ. Crucially, the draft does not mistake this restricted rate-distortion preference for a theorem that compression discovers semantic composition. Whole-scene atoms, joint-block quantization and other entangled codecs remain acknowledged alternatives, and the composition endpoint requires additional functional evidence.

## Resolution of the four required revisions

1. **Template edits and cached descriptions are well defined.** Template IDs remain stable. A changed ordered argument signature invalidates descriptions for that template; unaffected templates retain their candidates. Signature-preserving rewiring retains argument lists but re-executes and rescores them. The parser has fixed maximum capacity and retains its parameters. Validation search uses a fresh cache and equal initialization/refinement allowances for every candidate. These rules remove the invalid-description and unspecified cache-advantage problems.

2. **The parser and graph-selection score are definite.** The reader is autoregressive over the template and then its arguments. Joint teacher-forced cross entropy trains it, while deployment greedily conditions on its own preceding selections. Graph proposals are selected by this actual greedy deployment score. The global graph cost is amortized by training size \(N\), including on source validation. Searched explanations and greedy outputs remain distinct reported outcomes.

3. **The argument-rate ablation is unambiguous.** Its equation removes the per-image argument cost while retaining the global graph-description term. Candidate explanations are ranked by distortion alone, and graph selection uses greedy distortion plus the retained global term. Capacities, parser, proposal mechanisms and search budgets are otherwise held fixed. The draft correctly assigns any composition shared with this control to the structure or procedure rather than automatically crediting the argument-rate term.

4. **The DAG composition assay is operationally coherent.** Each selected motif has four distinct operand nodes forming an antichain, with disjoint lower-call operand pairs and an actual upper consumer. Operands may be computed states as well as literal arguments. Receiver routing and bindings stay frozen; substitutions clamp the selected states and recompute all affected descendants, including fan-out. Donors use their own ordinary greedy encodings. Unsupported donor or receiver mappings count as failed coverage rather than being filtered away. The draft additionally requires transfer to the actual encoder root and a response to changing the upper state, so an unused internal circuit is insufficient.

## The strengthening is appropriate

The concrete block-quantization counterexample is important: a single eight-bit dictionary ID can represent a joint pair more cheaply than two separate eight-bit IDs. The matched flat/block codec control therefore addresses a real surviving competitor. A flat codec without compatible state interfaces is correctly assigned an unavailable composition assay rather than an artificial failure; interface-matched fixtures provide the grader's negative controls.

The three predeclared motifs separate fine-grained composition from composition between coarse blocks. Passing the coarse motif alone does not establish scalar primitive recovery or formation of the within-pair products. Requiring every motif to be reported, retaining template coverage failures and controlling familywise error for an any-motif claim prevents favorable granularity from being chosen after the result.

The positive fixture under a consistently transformed, non-axis-aligned coordinate system is a useful check that the assay recognizes functional composition rather than merely axis alignment. The explicit requirement to respect state, coefficient and probe bounds avoids assuming arbitrary coordinate transforms preserve the architecture's constraints. The final fixture must be verified in the future implementation; its existence is not claimed to have been tested here.

The reader-learning audit now states the correct credit path. Reconstruction quality and description cost can change the selected hard program, which changes the reader's supervised target and its actual update. This is meaningful training of the deployed reader, but it is not reconstruction backpropagation through an argmax. The draft explicitly avoids the incorrect claim that detaching a target eliminates the reader's cross-entropy gradient. Frozen-reader, confidence-invariance, ordinary executor-gradient and independent-interpreter checks address distinct parts of the implementation.

## Minor wording correction resolved

During review I flagged that “uniform program prior” could be read as uniform over the union of all complete descriptions. With different arities, that is not true. The formula

\[
\pi(t,a)=\tfrac14\,256^{-A_t}
\]

was already correct: it is uniform over template IDs and, conditional on a template, uniform over its argument assignments. The final reviewed draft now states that distinction explicitly and uses fixed-prior sampling terminology elsewhere. This correction is resolved; no mathematical change was needed.

## Scope of approval

The proposal guarantees a counted discrete observation channel and execution of shared operations inside the exposed encoder. It does not guarantee semantically meaningful arguments, successful joint search, useful generalization on arbitrary images, or freedom from optimization failure. Its width, operation rank and dictionary impose substantial expressivity and quantization limits; its finite candidate and graph search may not discover an available good solution. Those are substantive outcomes to measure, not gaps concealed by the present claim.

A future execution manifest still needs to freeze optimizer and search budgets, dataset splits, concrete control capacities, fixture definitions, probe bounds, numerical composition criteria, confidence procedures and multiplicity accounting before any private test results are available. Deferring those execution details is acceptable for this proposal-only request. The cancelled campaign remains stopped, and no experiment has been authorized by this review.
