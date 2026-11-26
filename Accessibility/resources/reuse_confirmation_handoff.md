# Experimental Handoff — Establishing Reusable Interaction Learning

## Objective

Our current research direction is to learn reusable nonlinear functions from unlabeled observations, allowing downstream linear models to predict interactions absent from the observation-generating mechanism.

We have promising three-seed results:

| Method | Unseen-interaction MSE |
|---|---:|
| Oracle factors + learned shared functions | 0.0096 |
| Oracle factors + fixed tanh features | 0.1308 |
| ICA + learned shared functions | 0.254 |
| JEPA + higher-order recovery + learned shared functions | 0.785 |

However, these results are preliminary. We need to establish whether the learned functions offer a **reliable label-efficiency advantage**, and independently diagnose why JEPA underperforms.

Reuse the existing experimental infrastructure and previous results. Do not repeat completed work unnecessarily.

## Experiment A — Establish a statistically convincing positive result

**Priority: Highest**

Run 20–30 independently generated observation worlds, varying:

- Unknown nonlinear functions, including tanh, erf, rational functions, and combinations.
- Interaction coefficients and observation noise.
- Which factor pairs appear in the observation-generating mechanism.

Preserve the shared-function assumption, but vary the actual functions between worlds. Include negative-control worlds where this assumption is violated.

Start with oracle factors to isolate the interaction-learning mechanism.

Compare:

1. Our learned shared-function head (`shared_moments` and `shared_prediction`).
2. Strong fixed tanh, spline, Hermite, and random-feature heads.
3. Fixed features selected using the same unlabeled observation data.
4. Learned non-shared pair heads.
5. A generic observation-prediction head.
6. A full fixed dictionary as a larger-capacity reference.

Match exposed feature width and downstream readout constraints. Report differing parameter counts and training costs.

Evaluate previously absent interaction pairs using downstream label budgets:

\[
n\in\{16,32,64,128,512\}.
\]

**Primary endpoint:** Unseen-pair MSE at 128 labels, learned shared functions versus the strongest prespecified matched-width fixed-feature baseline.

Also report label-efficiency curves, paired confidence intervals across independent worlds, and performance on observed pairs.

Critical safeguards:

- No factor labels or interaction labels during head fitting.
- No held-out interaction mechanisms in the observation-generation process.
- No downstream-label leakage into representation or head selection.
- Vary the function family independently of the experimental method.
- Keep datasets, evaluation targets, and noise paired between methods.

**Success criterion:** A reliable, practically meaningful improvement over strong fixed-feature baselines across independent worlds.

If the result disappears, identify whether fixed features already span the necessary functions or whether the learned head fails to recover them.

## Experiment B — Diagnose JEPA's representation bottleneck

**Priority: Highest — run in parallel with A**

Use exactly the same observation worlds.

Train JEPA on the original paired observations, then freeze the encoder.

Compare interaction learning using:

1. Raw JEPA coordinates.
2. JEPA with our post-hoc higher-order recovery.
3. JEPA with post-hoc DSReg.
4. ICA trained on the same available observations.
5. Oracle-best orthogonal rotation of JEPA coordinates.
6. Oracle-trained nonlinear factor recovery from JEPA coordinates.
7. Percentile-normalized coordinates where appropriate.

Methods 5 and 6 may use ground-truth factors **for diagnosis only**, never as deployable unsupervised methods.

Use the same interaction head and downstream evaluation for every condition.

### Questions to answer

- Can an optimal rotation substantially close the JEPA–oracle gap?
- If not, can a nonlinear decoder recover the factors accurately?
- Does nonlinear recovery also restore unseen-interaction prediction?
- Does percentile preprocessing help with learned JEPA coordinates?
- Is ICA's advantage robust across independent worlds and matched input information?

Report factor extraction errors, pair-product accessibility, and unseen-interaction MSE.

**Success criterion:** Identify which representation property prevents our interaction learner from working, and demonstrate a correction that closes a substantial part of the gap.

Distinguish a supervised oracle correction from a method that could actually be learned without factor labels.

## Experiment C — Validate the theoretical link

Use the experiments above to test our existing conditional theory.

In particular, test whether improving the amount and quality of observed interaction signal improves recovery of shared functions.

Vary the observed interaction graph so that some factors have strong identifying evidence, weak evidence, or no identifying evidence.

Measure whether missing interaction predictions deteriorate as the available evidence weakens.

Compare against the predictions of our theoretical error bounds wherever their assumptions hold.

This is a focused theory-validation experiment, not a new regularizer search.

## Execution and deliverables

Start with a three-seed implementation check, then carry out the prespecified 20–30-world confirmation for Experiment A. Run Experiment B in parallel where compute permits.

Prespecify primary comparisons before opening downstream results. Treat independent worlds, not repeated labels within the same world, as the main statistical units.

Produce:

- `REUSABLE_INTERACTIONS_CONFIRMATORY.md`
- `JEPA_RECOVERY_DIAGNOSTICS.md`
- `INTERACTION_IDENTIFIABILITY_VALIDATION.md`

Include raw per-world results, uncertainty, label-efficiency curves, negative controls, and reproducible configurations.

## Final decision

At completion, answer three questions explicitly:

1. **Does learning shared nonlinear functions improve unseen-interaction prediction relative to strong fixed features?**
2. **Does this improvement survive genuinely learned JEPA representations?**
3. **If not, what exactly prevents it?**

Do not initiate another architecture or regularizer sweep unless the results provide a specific reason.

The desired contribution is a concrete result about **when unlabeled observations enable reusable nonlinear interactions**, supported by both theory and experiments.

Even if JEPA underperforms ICA, a robust positive result for reusable functions with well-identified factors could be publishable as a representation-learning result. Report that distinction clearly.