# Learning representations through shared programs

Revision 3. Proposal only. The cancelled Matryoshka campaign and diagnostics remain stopped. This document does not authorize implementation or experiments.

## The proposed change

The image reader chooses a short description of an image: which shared program to use and which entries from a learned dictionary to supply as arguments. Executing that program produces the encoder's actual representation and intermediate states. A single affine head reconstructs the complete image from the final state. The reader cannot send continuous hidden vectors, confidence scores, an image residual, or a separately calculated answer to the executor or head.

Programs are shared across images. Their argument counts and wiring are learned within fixed limits. Training trades reconstruction error against how many bits each image must supply. If a relationship can be computed from arguments already available, the program can avoid requesting another argument for it. A shared program can also use a computed result as an input to another operation. This is a concrete preference for computation under a restricted information budget, rather than a claim that generic compression must discover composition.

The proposal is a structured discrete autoencoder. Its distinctive restriction is that the deployed encoder exposes executed program states, with real observation-dependent choices limited to a counted discrete channel. It remains possible to learn a compact entangled coding scheme. Success therefore requires evidence of functional composition in these executed states, not merely short descriptions or repeated program calls.

Training uses complete individual observations only. There are no supplied factor values, factor identities, true factor counts, operation meanings, counterpart identities, image patches, interventions, temporal prediction targets, teachers, or downstream semantic labels. Image-to-vector flattening is sufficient; the learning rule does not depend on spatial partitioning. Finite dictionary size, state width, program count and maximum argument count are explicit capacity assumptions, not claims to know the hidden variables.

## Why this differs from the failed encoder

The previous unrestricted reader could supply sixteen continuous whole-image codes. It could read an observable relation directly and place the answer in a code before the combining stages. The mixed-image renderer makes this particularly easy because values such as \(ab\) have their own visible basis patterns. Reconstruction can reward reading that pattern without recovering the computation \((a,b)\mapsto ab\).

Here the reader selects dictionary indices. The shared dictionary and executor must explain what those indices mean. It cannot create a fresh floating-point embedding for each image. Program structure is shared at the dataset level, so there is also no per-image graph, set of coefficients, or uncharged routing trace carrying the answer.

The execution remains inside the deployed image-to-representation path. The entire frozen encoder is

\[
E_{\phi,\Theta}(x)=\operatorname{Exec}_{\Theta}\bigl(\widehat t_\phi(x),\widehat a_\phi(x)\bigr).
\]

The only observation head is \(\widehat x=W E(x)+b\). Downstream readouts and composition tests cannot access the parser's hidden activations, atom indices, probabilities, raw image, or an additional nonlinear decoder. Calling this computation part of the encoder is not itself evidence: independently sourced intermediate states must actually work in its existing consumers.

## A finite architecture

Initial capacity choices for a future small study are a dictionary of 256 learned vectors, four learned binary operations, state width 32, and four shared program templates. Each template may have 1 to 16 arguments, 0 to 31 binary calls, and depth at most 6. These are bounded research settings, not a claimed scalable configuration for unrestricted natural images.

Each argument selects one dictionary vector \(e_k\in[-1,1]^{32}\). Arguments are anonymous; dictionary entries need not correspond to objects or physical variables. Continuous variation is represented approximately by discrete choices. Quantization error and possible merging of primitive values must be measured rather than hidden behind an accuracy average.

Each learned binary operation has the form

\[
f_r(u,v)=A_r u+B_r v+c_r+D_r\big[(P_r u)\odot(Q_r v)\big],
\]

with product rank 4. The same parameters apply at every call to that operation, regardless of image, template, node position or depth. Calls receive only their two actual input states. They receive no image features, routing confidences or context vector. The operation is affine in either input when the other is fixed; its explicit cross-input terms can form nonlinear relationships between two inputs.

Dictionary coordinates are directly projected into \([-1,1]\), rather than produced by a tanh. Project each row of \(P_r,Q_r\) to L1 norm at most one and each output row's concatenated coefficients from \(A_r,B_r,D_r,c_r\) to L1 norm at most one. Consequently the executed states remain in \([-1,1]^{32}\). Use a head with row L1 norm at most ten and bias magnitude at most five. These bounds are explicit scaling priors; they are not claimed to induce semantic composition. There is no tanh between the image parser and its discrete decisions, and no straight-through reconstruction gradient through a hard atom selection.

A template is a finite acyclic graph whose leaves are formal argument positions and whose internal nodes call one of the four operations. Parents must be distinct node references. Every listed argument and internal node must reach the output. Reusing a node in several later calls is allowed and charged in the global graph description. Different arguments may select the same atom: preventing equal values would impose a false semantic constraint. Distinct node references also do not guarantee distinct physical variables; this remains a shortcut to test.

All four templates are shared globally and have the same state interface. The image reader uses an autoregressive template-then-arguments distribution

\[
q_\phi(t,a\mid x)=q_\phi(t\mid x)
\prod_{j=1}^{A_t}q_\phi(a_j\mid x,t,a_{<j}).
\]

Use a complete-image MLP embedding followed by a recurrent categorical decoder with a fixed capacity of sixteen argument positions and 256 outcomes per position. Teacher-forced joint-program cross entropy trains it; no independently factorized marginals are substituted. Template edits never resize these layers. The proposal network is allowed to reason about the whole image; its only outgoing channel is the finite program choice. Primary deployment selects the most probable template, then greedily selects each argument conditioned on its own previous selections, with the lowest ID breaking ties. There is no test-time reconstruction search. Search-assisted decoding is a separately labelled diagnostic. Report parser parameters and training/search cost in addition to the executable library; the parser is not an unreported unlimited auxiliary model.

## What training minimizes

Use training-only centering and scaling. Let \(C\) be the training-set squared error of the constant mean predictor. Define normalized full-observation distortion

\[
d_i(p)=\frac{\|x_i-W\operatorname{Exec}_{\Theta}(p)-b\|_2^2}{C}.
\]

Here \(C\) uses the same per-observation sum over coordinates as the numerator. The empirical mean distortion of the constant predictor is therefore one on the training set. No factor metadata enters this normalization.

With four template IDs and 256 atom IDs, an image using template \(t\) with \(A_t\) arguments has the exact fixed-length description cost

\[
\ell(t,a)=2+8 A_t\quad\text{bits}.
\]

Every template has a known arity, so no per-image stopping or length code is missing. Its topology is global, not an unpriced per-image choice. Serialize each template once: five bits for arity minus one, five for call count, two bits per operation ID, sufficient fixed-width parent pointers for the existing node range, and a root pointer. These fields determine a finite decodable graph code. All dictionary, operation and head parameters have fixed float32 storage and fixed maximum dimensions; report their full size. They are a fixed global capacity budget, not an adaptive estimate of Kolmogorov complexity. Do not claim that a constant parameter-count term actively rewards reuse.

For fixed templates, choose a template uniformly and choose each of its argument IDs uniformly. This gives the prior

\[
\pi(t,a)=\tfrac14\,256^{-A_t}=2^{-\ell(t,a)}.
\]

It is normalized across all argument assignments of the four templates. It is uniform over template IDs and over argument assignments conditional on the template, not over all complete descriptions when arities differ. There is no learned autoregressive generative prior that could learn the relationships while the executor remains a dummy. The image-conditioned proposal distribution is an inference tool and does not replace this prior.

A precise training objective for the latent explanations is

\[
\mathcal J_\lambda(\Theta,\mathcal T,\{p_i\})
=\frac1N\sum_i\bigl[d_i(p_i)+\lambda\ell(p_i)\bigr]
+\frac{\lambda}{N}\ell(\mathcal T).
\]

Here each \(p_i\) is one complete discrete explanation of one observed image and \(\ell(\mathcal T)\) is the serialized global template description. A fixed library-parameter cost can be added for reporting and comparisons; within one fixed-capacity condition it is constant. This objective is a reconstruction and description-length criterion in a restricted model class. It is not a direct penalty for semantic composition.

For the bounded implementation below, infer an explanation by searching a retained finite candidate set \(\mathcal C_i\):

\[
p_i^*=\underset{p\in\mathcal C_i}{\arg\min}\;
\bigl[d_i(p)+\lambda\ell(p)\bigr].
\]

Break exact ties by a fixed lexicographic order over descriptions. Candidate search gives a feasible explanation, not a certified optimum over all programs. Do not marginalize over descriptions or add a posterior-entropy reward: many equivalent explanations must not cancel the explicit cost of the single description being used. The simple prior above supplies exploratory proposals and an interpretation of the code cost; there is no marginal-likelihood or bits-back coding claim.

The image reader is trained to reproduce these selected explanations. Its actual deployed score is the same expression with \(p_i\) replaced by its own greedy choices. Report both scores and their gap. Alternating inference, projected numerical updates and reader fitting need not monotonically improve the deployed score; no global convergence claim is made.

Use a small predetermined rate grid, for example \(\lambda\in\{1/4096,1/1024,1/256\}\), and retain the source-validation rate-distortion frontier. Compare methods at fixed relative distortion levels such as 0.1, 0.2 and 0.4; a method that cannot meet a level is infeasible there. Thresholds use only reconstruction, not semantic evaluation. Collapse remains possible at excessive rate pressure; constant and whole-image prototype solutions are measured explicitly and cannot support a composition claim. The values above are concrete starting settings to freeze before any execution, not outcomes selected from the old semantic tests.

## Why shared programs can save information

Suppose, illustratively, that three visible quantities are \(a,b,ab\). One interpretation transmits three separate atom choices. Another transmits two and uses a shared program that computes the third. With the code above, the latter saves eight bits per image at equal reconstruction accuracy. Graph wiring is paid for once across images. If the shared operation is already in the fixed library, its use does not add new parameters per example.

This comparison does not prove the two-argument interpretation wins against every possible coding scheme. A dictionary atom might encode a joint configuration, a program might decode an entangled bit string, and a different global parameter budget could change which solution is cheaper. A concrete competitor is a 256-entry dictionary storing every pair of two four-bit quantities: one eight-bit atom then replaces two separately transmitted eight-bit atoms without learning the desired rule. A matched block-quantization control must expose this possibility. Extra library weights must be included when comparing different architectures: saving eight bits on a few images does not automatically pay for a large neural module. The testable hypothesis is that sharing small computations across many argument combinations can improve the rate-distortion tradeoff and produce portable intermediate states under this restricted capacity.

Variable arity is essential to this stated pressure. If every template always takes sixteen arguments, \(\ell(p)=130\) is constant and training reduces to reconstruction plus a small global graph-size term. That version is an architectural control, not a reuse regularizer.

## A finite learning procedure

The procedure alternates hard explanation search, global parameter updates and image-reader updates. It is inspired by finite-candidate program inference; it makes no claim of exact posterior inference or an optimal program search.

Maintain up to sixteen distinct candidate descriptions per training image. Each inference visit forms a pool from those candidates, the reader's current greedy description, sixteen samples from the current reader, sixteen mutations, and sixteen samples from the fixed prior above. At least eight mutation proposals replace two or more arguments jointly where arity permits; four proposals change the template and redraw all its arguments. This permits coordinated changes rather than relying solely on single-code moves. Deduplicate descriptions and keep the sixteen lowest current values of \(d_i(p)+\lambda\ell(p)\). Re-execute and rescore retained candidates whenever the dictionary, cells, head or templates change. Never reuse stale numerical node values.

Choose \(p_i^*\) on the retained set. With those descriptions held fixed, update the actual dictionary, shared operations and affine head using their reconstruction losses. Update the actual complete-image reader using

\[
\mathcal L_{\mathrm{reader}}
=-\frac1N\sum_i\log q_\phi(p_i^*\mid x_i).
\]

Thus good image explanations produced by the current compositions train the reader to choose their arguments and template. Reconstruction quality and argument cost affect reader updates through the selected joint explanations. They do not backpropagate through an argmax. Report that distinction plainly. The reader is updated throughout learning, and primary evaluation uses its own decisions rather than the cached training explanations. Retaining multiple candidates preserves search alternatives; it does not introduce soft mixtures of dictionary vectors into execution.

Template learning uses bounded global proposals. Start with arities 2, 4, 8 and 16 and simple valid balanced graphs; these are initial capacities, not supplied variable counts. A proposal can add or remove an argument, change a cell ID, rewire a parent, or insert/delete a call, subject to the validity and size limits. Include compound edits that change several edges or an entire bounded subtree. Before execution, fix a small number of search rounds and proposals per round. A concrete small-study allowance is five rounds with four edited candidates plus an unchanged incumbent per round. Give every candidate the same 100 minibatches of joint inference/parameter/reader updates on copies. The selected candidate's full dictionary, cells, head and reader are installed together. Candidate models and their updates count toward the method's compute budget.

Keep template IDs stable. An argument signature consists of the ordered formal argument identities and its arity. If a proposed edit changes that signature, discard every cached description using the edited template and generate new valid descriptions with the new signature. Retain candidates for unaffected templates. If a rewire or cell edit preserves the signature, retain the argument lists but re-execute and rescore them. Remap graph references deterministically and reject invalid graphs. The reader retains all its weights and fixed maximum-position capacity; newly meaningful positions are retrained, not silently reinitialized. Its learned preferences may initially be poor after an edit, which is a search/credit difficulty to report.

Select graph proposals using **greedy deployed encoder** cost on an independent unlabelled source-validation subset \(V\):

\[
S_V=\frac1{|V|}\sum_{i\in V}
\bigl[d_i(\widehat p_\phi(x_i))+\lambda\ell(\widehat p_\phi(x_i))\bigr]
+\frac{\lambda}{N}\ell(\mathcal T).
\]

The amortization denominator \(N\) remains the training-set size. Ties retain the incumbent. Validation search, if reported diagnostically, starts from an empty cache separately for every candidate, uses the same four inference-refinement visits, and cannot update model parameters or affect graph selection. Its first pool contains greedy, reader-sampled and prior-sampled descriptions; mutations draw from this newly generated pool. No graph candidate inherits a validation cache advantage. Training caches are separate and follow the signature rule above.

Graph selection uses the source-validation reconstruction/rate criterion and global graph description; semantic labels are never available. Source validation is a model-selection set, so a separate untouched source test set and held-out composition sets are needed. Search incompleteness, amortization error, and structural learning are reported separately. Equal adaptation budgets do not guarantee an edited graph has had enough time to catch up with an incumbent. A proposed execution manifest must fix training steps, optimizer settings, seeds, proposal RNGs, validation sizes and total compute before any future run; none may be extended after private composition results.

Candidate scoring need not render an image for each description. With an affine head, squared error can be computed from \(W^\top W\), \(W^\top(x_i-b)\), and \(\|x_i-b\|^2\). This is algebraically identical, not a different target or teacher. Parser states are still excluded from reconstruction.

## Checks for shortcuts

| Candidate failure | What the structure prevents or charges | What still needs testing |
|---|---|---|
| Constant codes | Fixed observations impose measurable distortion; constants have normalized training distortion one | High rate pressure can still prefer collapse; reject it as composition and report infeasible fidelity levels |
| One atom per whole image | Dictionary is finite and globally shared; a larger dictionary increases the declared global budget | A prototype solution can win on simple data; compare it directly |
| Soft probabilities carrying the image | Only hard template and atom IDs enter execution | Audit every tensor crossing the parser/executor boundary |
| Image-specific graph or coefficients | Four globally shared templates and global cells; all instance choices are counted | Two template-ID bits and argument IDs can still encode entangled information |
| Expensive world model hidden in a latent prior | The generative program prior is fixed and simple | The inference network can memorize training decisions; test held-out greedy encoding separately |
| Bit packing or algorithmically generated codebook | Finite operation/library capacity and counted argument bits make its costs visible | This is a genuine surviving counterexample; reconstruction and program reuse cannot rule it out |
| Linear basis coding or disentanglement only | No structural prohibition: additive solutions are legitimate competitors | Require nonlinear interaction and actual-consumer reuse, not just variable probes |
| Repeated syntax without useful reuse | Template and cell IDs are shared | Require independently sourced argument and compound transfers with frozen routing |
| Saturated perception training | No tanh bottleneck and no straight-through reconstruction path | Search can stall, reader categorical choices can collapse, and cell gradients can still be small; monitor hard choices, proposal entropy, sensitivity and credit |
| Fake self-generated targets | All likelihood/distortion terms compare with real input observations | Latent cycle consistency or model-generated image agreement alone cannot establish semantic correctness |
| Reclassifying decoder reuse as encoder composition | Executed states are the only exposed encoder representation | Success requires composition in those states and existing consumers, with the parser fixed during substitution |

## What would count as evidence

The hypothesis concerns both learning an image parser and computing portable intermediate states. Report results from the greedy deployed encoder, the inference candidate cache on training data, and optional fixed-budget test-time search separately. A search result that the image reader cannot reproduce is an inference result, not encoder success.

Compare at least: the full program model; the same setup with every product branch removed; the same full model with argument-rate pressure removed; a flat/block discrete codec with matched argument-bit and global parameter budgets; and a frozen-reader control. A whole-image prototype reference and an untrained dictionary/executor reference expose simpler explanations. Report actual total training/search cost and both fixed-budget and matched-fidelity comparisons. Better reconstruction or shorter programs alone support only a coding result. A flat codec without binary state interfaces has composition assessment unavailable, rather than an invented failed measurement; interface-matched negative fixtures below test the grader's discrimination.

Define the argument-rate ablation precisely:

\[
\mathcal J_{\mathrm{no\ argument\ rate}}
=\frac1N\sum_i d_i(p_i)+\frac{\lambda}{N}\ell(\mathcal T).
\]

It ranks candidate explanations by distortion alone. Graph selection uses greedy validation distortion plus the unchanged global graph-description term with denominator \(N\). The parser, numerical library, allowed graph sizes, proposal mechanisms and search budgets are otherwise unchanged. The fixed program prior remains only an identical proposal generator. Actual description lengths are reported even though they no longer enter assignment ranking. If this control matches the full method's functional composition, credit the structure or training procedure rather than the argument-rate term.

The previous fixed-tree evaluator cannot be applied unchanged. The new evaluator must align the actual learned programs using source calibration only. Declare three two-level motifs before training: the fine-grained motifs \((a_1a_2)(a_3a_4)\) and \((a_5a_6)(a_7a_8)\), and the coarser motif with four operands \(A=a_1a_2\), \(B=a_3a_4\), \(C_1=a_5a_6\), \(C_2=a_7a_8\), lower outputs \(P=AB\) and \(C=C_1C_2\), and upper output \(G=PC\). These functions already occur in the simulated renderers. A success only on the third motif supports composition of coarse blocks, not scalar primitive recovery or learning the within-pair products.

For each template and motif, enumerate actual three-call subgraphs in which two binary calls feed a third. The four operands can be actual argument or computed nodes. Require four distinct operand nodes, none an ancestor of another; the two lower calls must directly consume their disjoint pairs, and their actual outputs must directly feed the upper call. All calls must reach the encoder root. Fit bounded affine probes on source images for candidate operand, compound and root states. Select one mapping per template and motif on a disjoint source selection set, then freeze mappings and probes before private evaluation. The finite enumeration and lexicographic tie rule use only the learned graph and source calibration. A missing motif or insufficient source calibration support counts as missing coverage, not a successful alternative chosen at test time.

Freeze the receiver's program choice and argument bindings. Insert actual states from independently encoded donor images at the four selected operand nodes, treating those replacements as clamped boundaries. Donors use their own normal greedy programs and the corresponding frozen source-calibrated node mapping. Do not force them into the receiver template or resample until a supported template appears. An unsupported donor or receiver contributes to failed coverage. Recompute **all affected descendants**, including every fan-out branch, in topological order; keep only unaffected cached states fixed. This makes a simultaneous insertion well defined for the four antichain operands.

Test local two-input response with independent donor quartets and test that the upper call consumes the assembled compounds correctly with different partner compounds. Also replace an already formed compound with one read from an independent observation. No inference rerun, graph reselection or decoder refit is allowed after a substitution. Evaluate both changed-semantics and same-semantics/different-context donors. To exclude dead computations, require correct transfer of the upper motif result to a frozen affine readout of the actual encoder root, including a changed-value response after replacing the upper state. Ablating the relevant cross-input computation must remove the corresponding downstream interaction; mere graph connectivity is insufficient. This distinguishes compatible internal states from a reader or a redundant branch that recalculates the answer elsewhere.

Semantic metadata belongs only to the evaluator. It can construct counterparts and score correctness after freezing the model; it cannot generate training targets or select training hyperparameters. Source naming is allowed to identify learned circuitry but cannot supply a new computational operation or transform a transplanted state. Report coverage of all selected templates on all receiver test images, including failures caused by template selection. Unsupported cases are recorded as coverage failures, not silently dropped from denominator averages. All three motif results must be reported; any claim based on at least one passing motif requires familywise error control across the three predeclared motifs. A conditional result on one template or one motif must be labelled as such and cannot count as a full-coverage encoder result.

A composition finding requires accurate independently recombined compounds, significant correct nonlinear mixed responses, use of those compounds by another actual learned call and the root, and both-child necessity. The additive control and interface-matched lookup/precomputed-answer fixtures must not receive a spurious pass. Validate with a functionally correct hand-built program fixture and a version transformed by a fixed non-axis-aligned invertible linear coordinate change, with states, operations and readouts transformed consistently. Verify that both fixtures obey all state, coefficient and probe bounds; arbitrary rotations need not preserve L1 bounds, so use a fixture with sufficient slack. Both should pass despite different coordinate alignments. This checks composition beyond axis-aligned disentanglement. Primary thresholds, family counts, confidence bounds and familywise testing procedure must be frozen in the future execution manifest; they must not be inherited silently from the incompatible old topology grader.

Audit learning credit before a future study. A controlled change in reconstruction quality or code cost within a fixed candidate pool must be able to change the selected joint description, the reader's cross-entropy target and its actual parameter update. With the reader explicitly frozen, its parameters must remain bitwise unchanged even if the executor improves. Holding program IDs fixed while changing parser confidence must leave executed states exactly unchanged. Detaching a target does **not** eliminate cross-entropy gradients in the reader; do not use that incorrect test or describe these updates as reconstruction backpropagation through discrete choices. Verify the library's ordinary reconstruction gradients separately and compare all hard executions with an independent small interpreter. Train/test IDs and semantic metadata must never be reader or executor inputs.

A useful first study is a small bounded feasibility test rather than another 180-run campaign. Begin with a world whose observable relations create potential argument savings and an additive rendering as a negative-pressure control. Failure to discover useful program states is a substantive negative outcome even if the new architecture reconstructs well. No larger study follows automatically.

## What is and is not established

The structure guarantees a finite discrete observation channel, shared executable operations and no continuous image-dependent bypass to the exposed state. The nonconstant argument cost creates a measurable tradeoff between transmitting another value and computing a value from available arguments. These are design properties.

It does not guarantee physical primitive recovery, nonlinear semantic composition, successful discrete search, or useful generalization on arbitrary images. In particular, compact entangled program codes remain possible. The method is generally definable for image or vector observations, but its likely practical scope depends on whether the data admit economical reusable structure at the chosen resolution and capacity. This is a new falsifiable structural hypothesis, not a theorem that observational data uniquely determine their causes.

## Research connections

[Elmoznino et al., A Complexity-Based Theory of Compositionality](https://arxiv.org/html/2410.14817v3) separates expressive representations from the simplicity of their construction out of parts. Its shared-computation intuition motivates studying the restricted coding advantage here; it does not establish that this encoder objective will discover semantic parts.

[Hu et al., GFlowNet-EM](https://proceedings.mlr.press/v202/hu23c.html) studies approximate inference over discrete compositional latent structures. [Hewitt et al., Learning to learn generative programs with Memoised Wake-Sleep](https://arxiv.org/abs/2007.03132) motivates retaining useful candidate explanations. The present finite-candidate procedure is not claimed to implement their full algorithms or reproduce their results.

[Tian et al., Learning abstract structure for drawing by efficient motor program induction](https://arxiv.org/abs/2008.03519) demonstrates reusable program abstraction under drawing-specific primitives. Here neither drawing primitives nor physical variables are supplied; removing those priors makes discovery harder and removes any basis for transferring their success claim directly.
