# Learning reusable compositions with Matryoshka representations

Revision 2. Proposal only; no implementation or experiments are authorized by this document. This replaces the spatial method in GENERAL_IMAGE_COMPOSITION_PROPOSAL.md as the proposed research direction.

Train a whole-observation encoder whose short and long representation prefixes must both reconstruct the observation. Inside that encoder, one learned combining operation repeatedly joins learned codes, including codes that are themselves compositions. No input patches, spatial partitions, crops, image masks, known variables, factor counts, intervention pairs, or next-step targets enter learning.

The hypothesis is indirect: nested prediction losses keep a small useful core available, additional coordinates can add information and computations, and a shared combining operation gives that core repeated opportunities for use. Matryoshka learning alone also permits compact entangled codes. A positive result therefore requires useful computed relationships to be formed and consumed again inside the actual encoder, including when its inputs come from independently chosen observations.

1. **The encoder and its assumptions**

   An observation \(x\) enters a learned global reader \(F_\theta\), which produces \(K=16\) ordered base codes of width \(d=64\). Each code can depend on the complete observation. These are capacity choices, not a supplied number of variables. An image adapter initially flattens an entire 32-by-32 RGB image into a vector; no patch embedding, region selection or missing-pixel task is used. The initial reader is a dense network with two 512-unit GELU hidden layers and \(16\cdot64\) outputs followed by coordinatewise tanh. It is trained from random initialization. Fixed-length vectors use the same architecture with the corresponding input width. Other modalities need an appropriate complete-observation adapter; their success is not assumed from image results.

   Apply bounded noise to every base and compound code:

   \[
   \mathcal B(h)=\frac{h+\epsilon}{1+\eta},\qquad
   \epsilon_j\sim\operatorname{Uniform}[-\eta,\eta],\qquad \eta=0.05.
   \]

   A fixed balanced binary tree pairs consecutive base codes, then consecutive compounds, until one root remains. This is a computational tree over learned channels, not a tree over image regions or a supplied scene grammar. The reader can learn what information occupies each position. The tree has finite capacity and favors hierarchically expressible computations; it does not learn arbitrary graph topology. No input-dependent routing, slot identity, depth identifier, external geometry or raw-input skip connection enters a merge.

   Every internal node uses the same separately affine cell \(C_\phi\). For output coordinate \(j\),

   \[
   C_\phi(u,v)_j =
   a_j^\top u_{1:j}+b_j^\top v_{1:j}+\beta_j
   +\sum_{r=1}^{8}d_{jr}
   (p_{jr}^\top u_{1:j})(q_{jr}^\top v_{1:j}).
   \]

   Its output is passed through \(\mathcal B\) before any consumer sees it. Linear terms can retain or combine information; the products operate across separate incoming codes. All coefficients are shared across nodes and depths. There is no post-merge GELU, clipping, LayerNorm, content-dependent scale, gate, self-product within an input, or nonlinear prediction head.

   Constrain every \(p_{jr},q_{jr}\) row to L1 norm at most one, and the concatenation \([a_j,b_j,d_{j1:8},\beta_j]\) to L1 norm at most one. Euclidean-project the actual parameter rows initially and after each optimizer update, retaining optimizer state and logging projection magnitudes. These constraints and fixed affine noise keep every port in \([-1,1]\). Initialize the linear terms to \(0.45u_j+0.45v_j\), bias zero, cross coefficients with total absolute mass 0.1, and random product rows normalized to L1 mass one. The same masked parameter tensors are used for every prefix; forbidden upper-triangular entries are absent parameters, not merely initialized to zero.

   With a sibling fixed, each merge remains affine in the other input. This prevents that merge from newly forming products within one child code. However, the global reader is nonlinear and can precompute relationships or broadcast the complete scene into several codes. The old patch-locality guarantee is explicitly withdrawn. Our tests below must identify what the actual merge computes and uses; architecture alone cannot establish primitive discovery.

2. **Genuine Matryoshka prefixes**

   Let \(z(x)\in\mathbb R^{64}\) be the actual noisy root representation. Train prefixes \(m\in\{8,16,32,64\}\). Coordinate \(j\) at every merge uses only coordinates \(1:j\) of its children. Consequently, truncating all base and intermediate codes to \(m\) before computation produces exactly \(z_{1:m}(x)\), with corresponding noise draws paired. No tail coordinate can enter a shorter composition through a dense mixing matrix or normalization.

   This is a nested representation, not four unrelated roots. Larger prefixes admit additional coordinates from the global reader as well as further combinations. They are not claimed to create observation information solely by recomputing an earlier prefix. The global reader sees the full observation at every budget and never receives \(m\); it can still place extensive information in early coordinates. Prefix truncation does not guarantee that important semantics disappear.

   The primary target is the full observation itself, centered and coordinatewise scaled using training-split statistics with standard-deviation floor 0.05 for image values in \([0,1]\). The reader receives this same standardized observation. Vector benchmarks define their units and scale floor in their immutable dataset specification. There is no teacher, trainable target branch, augmentation equivalence, or semantic target. Full-observation reconstruction makes target retention auditable but may favor texture, nuisance or ordinary compression.

   A single affine head, shared by column restriction across budgets, predicts the fixed target:

   \[
   \widehat t_m(x)=b+W_{:,1:m}z_{1:m}(x),\qquad
   L_{\mathrm{nested}}=
   \mathbb E_{x,\epsilon}\frac14
   \sum_{m\in\{8,16,32,64\}}
   \frac{\|\widehat t_m(x)-t(x)\|_2^2}{\dim t}.
   \]

   Constrain each full row of \(W\) to L1 norm at most 10 and each bias magnitude to at most 5 by actual parameter projection; prefixes inherit the bounds. This limits tiny-signal amplification rather than silently undoing the port-noise constraint. The affine head sees only one root prefix, not base codes, intermediate nodes, or raw observations. All prefix losses update the actual global reader and composition parameters jointly. No separate reuse predictor or detached learned codes are trained afterward.

   Each prefix carries the same reconstruction task. Smaller prefixes are allowed to perform worse; there is no loss enforcing equality with the full representation, equal information across budgets, or equal semantic accuracy. There is no grouping-agreement term: arbitrary reassociation of learned operands need not preserve their meaning.

3. **Why composition might become useful**

   Early coordinates must remain useful when later ones are inaccessible. This can discourage a representation whose broad useful features disappear into many specialized exceptions. Shared cells also make it possible to apply an already learned operation at multiple positions and depths. An affine output head leaves nonlinear recombination inside the encoder.

   Together these provide a plausible preference for stable inputs and reusable calculations. They do not prove it. Ordered PCA-like mixtures, task-specific summaries, whole-scene codes and an encoder that ignores its product terms can all have good nested reconstruction loss. A larger prefix may only refine compression. A constant representation is also a stationary or poor optimization outcome even though varying fixed targets impose a measurable constant-prediction error floor.

   A concrete counterexample is a reader that duplicates an ordinary Matryoshka embedding into all 16 base codes, while the cell approximately averages or passes these copies onward with its product coefficients zero. Prefix prediction can improve without any learned reusable nonlinear composition. Port noise and parameter bounds do not eliminate this solution. Independently sourced port quartets and actual-consumer tests are needed to distinguish it; the training objective is not claimed to rule it out.

   The proposal seeks functional reuse, not uniquely aligned physical coordinates. Extra context information in a code does not automatically invalidate a useful composition. Conversely, good primitive probes, low reconstruction error, shared weights, or different prefix accuracies do not by themselves count as composition.

4. **Comparisons and training contract**

   The primary comparison is the identical reader, cell, noise, head, initialization distribution and data stream trained only with the full-width reconstruction loss. Its loss has total weight one, matching the average nested loss. Both receive the same 50,000 AdamW updates, learning rate 0.0003, weight decay 0.01, batch size 32 and five random seeds. Final checkpoints are primary. Report actual time, memory, loss-evaluation FLOPs and cumulative data exposure; the four prefix heads add work and supervision, so equal update count is not equal total compute.

   Include a separately declared compute-matched full-width-only run with \(N=\lfloor50{,}000F_{\mathrm{nested}}/F_{\mathrm{full}}\rfloor\) updates. Here \(F\) is the documented estimate of forward, backward and update floating-point operations per batch for the frozen implementations and shapes, including all prediction heads. Use four direct prefix head evaluations in the nested implementation; do not choose an implementation after viewing semantic outcomes. Fix the profiler/accounting rules and report any uncounted operations. For timing, use the same hardware and batch stream, 100 warmup steps followed by 200 measured steps, repeated three times on sacrificial untrained copies; report median per-step time, including gradient computation and parameter projection but excluding evaluation and file I/O. Discard these copies and restart campaign models from their prescribed initial states. All profiling occurs only in a future implementation phase. Time and FLOPs are different resource measures; an estimated-FLOP match is not a claim of equal wall-clock time.

   Required controls are:

   - The same Matryoshka model with all \(d_{jr}=0\) and inactive product parameters removed. This is an additive composition stage, not an additive function of raw input: its global reader can precompute nonlinear answers.
   - A global MLP producing a direct 64-dimensional Matryoshka embedding with the same affine head and target. It tests ordinary nested compression. Match parameters approximately and report actual discrepancies; native representation tests apply, and nonexistent composition interfaces are marked unavailable.
   - The recursive Matryoshka model with independent cell weights at each depth. The width-matched variant uses rank 8 at all four depths. The parameter-matched variant keeps width 64 and uses ranks \(2,1,1,1\) from the lowest merge upward, leaving reader and head unchanged. A rank-\(R\) triangular cell has \(4224(R+1)\) scalar parameters, so these four cells match the shared rank-8 cell's 38,016 parameters. Verify counts in the future implementation and disclose any discrepancy rather than adjusting after outcomes. This comparison changes the distribution of rank across depths; neither control isolates every capacity dimension.
   - An untrained copy of the exact recursive encoder, with the same source-only probe and route-selection budget as trained models. Random nonlinear features can support these diagnostics.
   - Constant-prediction and one-child references. Also retain the full-width-only results at all truncated budgets; poor short-prefix reconstruction is expected and not evidence of worse composition.

   Main composition assessments use width 64 with identical protocols across models. Widths 8, 16 and 32 are secondary budget curves, with their source probes fitted separately under the same fixed rule. A benefit must not be inferred merely from smaller-prefix accuracy. No coefficient, checkpoint, teacher, noise amplitude, route search or success threshold is selected using private test outcomes.

   Before future execution, freeze data identities/splits, renderers, input preprocessing, exact layer initialization, RNG policies, timing procedure, optimizers, calibration/test inventories, route-selection algorithm and criteria in an immutable manifest. Dataset feasibility and annotation coverage can be checked model-independently; unavailable required tests are reported rather than replaced after outcomes are known.

5. **Future implementation checks**

   These are required before a training campaign, not experiments to run now.

   Verify exact prefix agreement between a full-width forward pass and a physically truncated graph under corresponding noise, within absolute tolerance \(10^{-6}\). Check separate affinity by the midpoint identity at fixed sibling/noise, parameter norms, code bounds and actual post-projection updates. Record checks during training as well.

   Isolate a short-prefix loss and verify that it updates both the global reader and active composition coefficients. Its derivatives with respect to omitted base-output coordinates must be zero. Shared reader hidden parameters can still receive gradients and change multiple outputs; that is not a leak. Isolate the product route to verify a nonzero gradient contribution and an actual reader update; repeat with the base-code path detached, with cell parameters frozen but computation preserved, and with the root output detached. These have different expected gradient boundaries. No claim about semantic learning follows from gradient connectivity alone.

   Audit actual parameter/noise scale, saturation in the reader tanh, effective code rank, both-child influence, product-branch magnitude and gradient norms at depth. Primary assessment keeps \(\eta=0.05\), using 16 predetermined noise repetitions per observation. Value MSE averages individual noisy-run errors; only paired response contrasts average repetitions. Noise-free scores and fixed \(\eta=0.025,0.1\) shifts are diagnostics with no refitted decoder. Quantized ports may be reported separately, but cannot justify the primary affine argument because quantization is nonlinear.

6. **Data and source-only assessment**

   Training receives individual complete observations only. Calibration annotations, primitive values, pair identities, renderer equations and matched counterpart identities belong exclusively to the evaluator after the encoder is frozen.

   The future controlled study includes (a) whole-image globally mixed visual patterns with recurring nonlinear interactions, (b) complete multi-object or multi-part images with relational structure and nuisance variation, and (c) a non-image vector rendering of a nonlinear factor system. Include a simple additive rendering as a negative-pressure condition. Image layouts must not be fed to the model as slots or regions. At least one positive-pressure family must contain repeated compound relationships that actually affect observations; arbitrary high-order diagnostic products need not help reconstruct every dataset.

   The immutable renderer specification fixes the interaction families, signal-to-nuisance ranges, independent factor variation and source/held-out combinations before training. It must include a range of true factor counts, such as 8, 10 and 12, without changing the learner's 16-port capacity or telling it the count. For controlled analytic products, select eight recoverable scalar attributes in \([-1,-0.75]\cup[0.75,1]\) with balanced signs. This keeps high-order products from becoming nearly constant. Their visible identity and value must be inferable from the observation itself, not a hidden sample ID. Remaining attributes, appearance and observation layout vary independently. Fixed real-image annotations can support further assessment, but absent counterpart coverage limits any natural-image claim.

   Four disjoint evaluation resources are kept separate from encoder training: 4,096 source observations for primitive-probe fitting; 2,048 source observations for selecting the port assignment; 4,096 source observations for compound-probe fitting; and private held-out families for scoring. Sharing underlying configurations across these splits is forbidden. Nuisance renderings of one configuration remain in the same split.

   Primitive readouts are affine maps of one actual base code; compound readouts are affine maps of one actual internal code. No readout sees other nodes, input pixels, target vectors, geometry or metadata. Fit source-target centering/scaling only; do not normalize code coordinates by their variance, which could amplify a tiny hidden answer. Use ridge penalty 0.001 with an L1 bound of 10 on each coefficient vector and intercept magnitude at most 5 for the standardized target. Each source observation has 16 noisy encodings with total weight one. Undo the fitted target centering and scaling in every semantic readout before computing predictions, mixed differences, sibling-response contrasts or donor errors. Thus \(r_P\) below returns \(q_P\) in its original units; only the final error metrics are normalized by source variance. No nonlinear or test-refitted probe is allowed.

   Select one actual eight-leaf native subtree and a one-to-one assignment of the eight assessed primitive attributes to those leaves. Enumerate only assignments respecting the declared diagnostic hierarchy: attributes 1,2 share one two-leaf node \(A\); attributes 3,4 share its sibling \(B\); attributes 5,6 share node \(C_1\), and 7,8 share its sibling \(C_2\); their parent \(C\) is the sibling of \(P\), the parent of \(A,B\). Allow left/right swaps at each of these seven internal nodes. There are at most \(2\cdot2^7=256\) assignments across the two eligible eight-leaf subtrees. Select the assignment minimizing summed source-selection primitive MSE; break ties lexicographically. The tree, learned parameters and port order are never changed. This is a finite evaluation search for an existing circuit, not a new learned composer. Log the full search inventory and apply the same budget to every recursive reference.

   Freeze that mapping before fitting compound probes. It need not correspond to unique physical axes. Poor primitive recovery is reported rather than repaired by larger post-hoc search. Fixed mapping and probes must be reused across source and held-out compositions, nuisance changes and noise repetitions.

7. **Proving a positive result means operational reuse**

   The diagnostic example uses

   \[
   q_A=a_1a_2,\quad q_B=a_3a_4,\quad
   q_{C_1}=a_5a_6,\quad q_{C_2}=a_7a_8,\quad
   q_C=q_{C_1}q_{C_2},\quad
   q_P=q_Aq_B,\quad q_G=q_Pq_C.
   \]

   These are evaluator quantities, never training targets or hard-coded rules in the learner. Fit the same source-only affine protocol separately for all seven actual nodes \(A,B,C_1,C_2,C,P,G\). Primitive recovery and the simpler pair relationships are reported alongside this stringent nested test. Failure on these particular products does not establish that every possible reusable computation is absent.

   **Independent source codes replace the locality assumption.** For each receiver configuration, source each assessed leaf code from a separately chosen complete donor observation with the matching value of its assigned primitive but independently changed other factors and nuisance. Every donor's other primitive values, including variables used by sibling ports, must vary independently of the receiver and of the other donors. Do not take sibling codes from the same donor image. Cache the actual noisy ports, insert them into the fixed native subtree and execute its existing cells. Compare native and substituted semantic predictions with a separately observed complete counterpart having the intended combination. No new cell, decoder, route or alignment is fitted.

   This prevents relying on a source observation's coincidental partner value. A base port may still carry irrelevant global context; the decisive question is whether the actual consumers consistently use the assigned information across independent donor contexts. Report full-port context variation as a diagnostic, but do not require pure or disentangled coordinates. Changing irrelevant donor context must preserve the scored semantics across the declared coverage. The complete observed counterparts exist only in evaluation and are selected or generated by fixed rules; training sees no intervention labels or matched pairs.

   **Locate where the nonlinear relationship is formed.** Use four combinations of independently sourced actual inputs \((u_0,v_0),(u_0,v_1),(u_1,v_0),(u_1,v_1)\) at a fixed merge. Reuse the exact cached \(u_i\) across both partners and \(v_j\) across both partners. Hold the rest of the actual graph and corresponding port noise fixed. With an affine readout, compute the four-way mixed difference \(\Delta \widehat q=\widehat q_{11}-\widehat q_{10}-\widehat q_{01}+\widehat q_{00}\), and compare with the nonzero semantic \(\Delta q\). Select families with \(|\Delta q|\geq0.2s_q\), using source-calibration standard deviation and truth only. Average 16 paired repetitions.

   This mixed difference is created at the tested merge even though the global reader is nonlinear. The additive-composition reference has exactly zero mixed difference on these cached-port quartets at that merge; its native-image mixed difference need not be zero. Distinguish those tests throughout. At \(A,B,C_1,C_2\), vary the two primitive ports; at \(C\), vary its two compound operands; at \(P,G\), vary their corresponding compound inputs. Native whole-observation encodings have separate value and transfer requirements; they are not subject to an algebraic zero-interaction claim.

   **Measure the computed information actually consumed.** At \(P\), hold two actual sibling codes \(v_0,v_1\) fixed with \(|q_{B,1}-q_{B,0}|\geq0.2\), and define

   \[
   c_A(u)=
   \frac{r_P(\mathcal B(C_\phi(u,v_1)))-
         r_P(\mathcal B(C_\phi(u,v_0)))}
        {q_{B,1}-q_{B,0}}.
   \]

   This is a functional of the actual \(A\) code derived from the existing cell and frozen parent probe. No extra decoder is fitted. It should recover \(q_A\), including the mixed difference obtained by independently varying \(a_1,a_2\) through cached primitive ports. Repeat symmetrically for \(c_B\), and at the next merge for \(c_P,c_C\). Require both accurate values and the correct nonlinear cross-effects. For \(c_P\), vary the independently built \(A,B\) operands; for \(c_C\), vary its independently built two-pair operands. True sibling gaps only normalize evaluator contrasts; the model never receives them. Pair corresponding noise and hold sibling states fixed within each quartet.

   **Test the product route itself.** At each assessed merge, form the anchored additive replacement

   \[
   \widetilde C(u,v)=C(u,v_0)+C(u_0,v)-C(u_0,v_0),
   \]

   using fixed source-calibration mean codes \(u_0,v_0\), then apply one original port-noise draw and execute unchanged ancestors. This removes the bilinear mixed component while retaining the cell's anchored single-input responses. On the same independently crossed cached-port quartets with other graph inputs/noise fixed, the local mixed difference must vanish at each of \(A,B,C_1,C_2,C,P,G\). At \(A,B,P,C\), also require loss of the corresponding downstream consumed cross-effect measured by \(c_A,c_B,c_P,c_C\). At \(G\) and the two \(C\) pair nodes, the required ablation gate is their defined local probe interaction; no unspecified further semantic consumer is assumed. These exact-zero statements do not apply to separately encoded native-image quartets, whose global-reader inputs can all change. Native accuracy and native-compound transfer remain required empirical checks. Report value damage too, but damage alone is not evidence of correct composition. This is a diagnostic ablation, not additional training.

   **Transfer previously computed compounds.** Cache an actual \(A\), \(B\), \(C\) or \(P\) node from another complete observation with matching relevant attributes but independently different nuisance and other factors. Insert that code into the receiver's existing graph and recompute its original ancestors. Also test compounds built from the independently sourced primitive ports above. Both donor types must pass; newly built-code recombination alone could be an evaluator-created circuit that differs from the native representations. Changed-semantic substitutions are scored against actually observed counterparts with the changed combination, not the old receiver truth. No extra noise is added at a cached splice; paired receiver noise is retained downstream.

   All quantities refer to the same learned cell at every depth and to actual deployed encoder ports. No geometry or depth switch can select a different template. The claim remains functional reuse of a learned computation, not recovery of a unique multiplication neuron or a universal latent decomposition.

8. **Coverage, criteria and interpretation**

   Require separate held-out strata for new combinations of familiar values, independently changed donor contexts/nuisance, and the larger true-factor-count setting. For each controlled family and stratum, require at least 256 independent configuration/quartet families per requisite local and consumed interaction and 256 compound donor pairs, with at least eight independently sampled donor-context sets per intended configuration. Freeze eligibility, sibling gaps, donor schedules and exclusions before scoring. Never select the most favorable donor or noise realization.

   Normalize value MSE by the appropriate source-calibration variance; zero variance makes a quantity unavailable. Normalize interaction error by \(\sum(\Delta q)^2\). Primary full-width success requires: native primitive and compound normalized MSE at most 0.20; independently recombined compound MSE at most 0.25; excess error over native at most 0.05; local and consumed mixed-difference normalized error at most 0.25; and consumed-summary value error at most 0.25 for all four functionals. The seven-node accuracy, local-interaction and coverage inventory includes \(C_1,C_2\) explicitly. Compound transfer at \(A,B,C,P\), using both actual native donor nodes and independently built donors, additionally requires MSE at most 0.25 and excess over native at most 0.05 at the assessed consumers. All four consumed-functional value/interaction tests use both donor types.

   On cached-port quartets, the anchored additive ablation must reduce the truth-aligned mixed-difference coefficient to magnitude at most 0.10 of truth and increase normalized interaction error to at least 0.75, locally at all seven nodes and downstream through the four defined consumed functionals. Define the truth-aligned coefficient as \(\sum\Delta q\,\Delta\widehat q/\sum(\Delta q)^2\). These algebraic ablation gates are not imposed on native whole-observation quartets. Removing each varying child by its source mean must increase its parent's semantic normalized MSE by at least 0.10.

   Aggregate over each predeclared stratum separately, averaging individual noisy-run errors for values and paired repetitions for contrasts. Require appropriate one-sided 95% bootstrap bounds over independent configuration families, not renderings, donor draws or noise repeats. At least four of five seeds must pass in each claimed controlled family. Missing coverage is not a pass; a failed high-order product test is not proof of absence of all composition.

   A claim that Matryoshka training helps additionally requires an improvement over the full-width-only control on held-out normalized consumed-interaction error of at least 0.05, with a paired 95% confidence interval excluding zero, averaging the four prespecified consumed-function tests and strata equally within each family. Report local interactions separately. Evaluate this criterion separately against the equal-update control and the estimated-FLOP-matched control. A gain only at equal updates is reported as a benefit at equal updates with additional prefix supervision/work; it is not evidence of a compute-independent advantage. A benefit at matched estimated FLOPs requires that comparison to meet the same criterion. If the compute-matched control catches up, state that explicitly. Report per-seed, per-stratum and actual-time results. If both methods pass without a clear difference, the evidence supports the architecture but not added value from the nested objective. If only recovery or prefix reconstruction improves, report that narrower finding. A reconstruction tradeoff is acceptable and quantified; it does not waive composition accuracy.

   The random encoder receives identical probe and assignment search. A comparable random pass establishes available architectural features rather than learned composition. Additive-stage and mean-code controls must behave as algebra predicts on cached-port assays; otherwise audit the evaluator. A globally entangled representation that supports genuine independently recombined computations may count as functional composition; disentanglement is not imposed as the success definition.

   Natural observational data often lack exact matched counterparts. Report source-only probe evidence there as partial when needed; do not claim the full transfer criterion from approximate unverified matches. Controlled diagnostic construction does not establish causal identification. Success on structured simulations alone does not establish success across natural images or modalities.

9. **Research basis**

   Matryoshka representation learning trains useful nested embedding prefixes and includes a version with tied prediction-head weights. We adapt that objective to a recursively shared encoder with triangular prefix-preserving computation. The recursive architecture and composition tests are additional hypotheses, not results of that paper. [Kusupati et al., Matryoshka Representation Learning](https://arxiv.org/html/2205.13147v4).

   Matryoshka sparse autoencoders report reduced absorption of broad features by specialized ones and improved concept-isolation measures in existing model activations. This motivates studying stable feature availability. It does not establish our end-to-end reader or nested operational reuse; their dictionary nesting is not the same architecture proposed here. [Bussmann et al., Learning Multi-Level Features with Matryoshka Sparse Autoencoders](https://arxiv.org/html/2503.17547v1).

   Nested dropout recovers PCA under specified semi-linear-autoencoder conditions, providing a concrete reminder that nested representations can be ordered compression. [Rippel et al., Learning Ordered Representations with Nested Dropout](https://proceedings.mlr.press/v32/rippel14.html).

   The study is worthwhile if it distinguishes useful indirect pressure from these alternatives. Its outcome may be that Matryoshka stabilizes useful codes, that shared operations provide the benefit without Matryoshka, or that neither yields the tested reusable compositions.
