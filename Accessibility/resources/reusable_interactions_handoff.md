## Next Experiment: Learning Reusable Interaction Functions

### Objective

Test whether **learning nonlinear functions from observed interactions makes different, previously unobserved interactions easier to predict**.

This is our proposed alternative to the interaction-order regularizer that recently failed.

**Key difference:** Instead of merely penalizing high-order interactions, we now train the interaction head using an observable prediction task that provides a positive signal about which nonlinear functions are worth learning.

### 1. Proposed architecture

Reuse our pretrained, disentangled JEPA representations. Keep the encoder and recovered coordinates frozen.

For each coordinate \(U_i\), learn a small scalar function

\[
q_i(U_i).
\]

Construct interaction features

\[
H(U)=\big(q_i(U_i)q_j(U_j)\big)_{i<j}.
\]

Each \(q_i\) is shared across every pair involving factor \(i\).

Train these functions by reconstructing observed signals using a linear combination of the interaction features, plus a separate additive branch:

\[
\hat X
=
b+\sum_i g_i(U_i)
+\sum_{i<j} W_{ij}q_i(U_i)q_j(U_j).
\]

Here \(X\) may be the original observations or fixed linear observation sketches. Do not use downstream task labels.

The fitting procedure should not receive the true interaction graph, individual factors, or true scalar functions.

Center and normalize learned functions using actual unlabeled coordinate distributions.

### 2. Main experiment: reuse on unseen interactions

Start with five independent synthetic factors.

Construct observations containing interactions between only five factor pairs, for example:

\[
E_{\mathrm{observed}}
=
\{(1,2),(2,3),(3,4),(4,5),(5,1)\}.
\]

The remaining five pairs are completely absent from all observation-generation channels used for training.

Use unknown, smooth nonlinear functions shared across observed and unobserved pairs. Start with odd functions, such as random mixtures of tanh-like functions, for compatibility with our existing third-order factor recovery method.

**Important:** The generative process may use true factors to construct observable signals, but the learner must only receive those observations and frozen embeddings.

After training, freeze \(q_i\), construct the five unseen interaction features, and evaluate whether a linear readout can recover their true targets.

Use downstream label budgets 32, 128 and 512, plus a large-sample approximation-error evaluation. A few labels may calibrate scale and sign; do not claim zero-shot prediction unless the algorithm actually identifies them.

### 3. Essential baselines

Compare:

- Learned shared scalar functions.
- Fixed smooth functions, including tanh, splines and random features, at matched exposed width.
- Fixed polynomial/Hermite interaction features.
- A generic, non-shared observation-prediction head with matched output width.
- The complete fixed interaction dictionary as a larger-capacity reference.
- Oracle-factor coordinates as a diagnostic upper-control, never used for method selection.

A generic observation decoder that fits training observations perfectly but fails to expose unseen pairs would be a particularly useful negative control.

### 4. Required ablations

**Training signal:**
- Normal observations with reusable interactions.
- Remove observable interaction signals.
- Use unrelated functions for different pairs, violating reuse.
- Remove the identifying signal for one factor.
- Vary observation noise and interaction strength.

**Representation quality:**
- Oracle factors.
- Frozen JEPA + post-hoc disentanglement.
- Frozen raw JEPA.
- Controlled perturbations of recovered coordinates.

**Objective:**
- Observation prediction alone.
- View alignment alone.
- Combined observation prediction and view alignment.

Do not add the old interaction-order regularizer until we establish that the new learning signal actually produces useful functions.

### 5. Also diagnose the previous experiment cheaply

Before new encoder training, reuse the saved order-generalization checkpoints to distinguish:

1. Feature-scale failure: whiten the existing frozen head under its actual empirical distribution.
2. Feature-selection failure: refit the spectral head using actual covariance.
3. Capacity-allocation failure: allocate equal capacity to each pair.

Keep readout budgets and evaluation conditions matched. These are diagnostics, not the primary reuse experiment.

### 6. Execution priority

**Stage A:** Reproduce the existing small oracle-coordinate mechanism test (previous mean unseen-pair MSE approximately 0.0015). Then run matched-width, finite-label comparisons on oracle coordinates.

**Stage B:** Run the same experiment on the saved learned/recovered JEPA encoders. Begin with three seeds, then 20 if the mechanism survives.

**Stage C:** If necessary, construct a new observation renderer where the interaction signals are part of the original observations available during JEPA pretraining, rather than auxiliary simulator-generated measurements added afterward. This is needed before claiming the full procedure learns composition from its ordinary self-supervised inputs.

### 7. What I want back

Provide a concise `REUSABLE_INTERACTIONS_RESULTS.md` with:

- Prediction MSE for observed versus unseen interaction pairs.
- Learning curves against downstream label count.
- Shared learned functions versus fixed and non-shared baselines.
- Observation reconstruction error and interaction signal strength.
- Sensitivity to imperfect factor recovery.
- Paired uncertainty across independent seeds.
- Raw results, configurations, and reproducibility checks.

**Primary success criterion:** Learned shared functions provide substantially better accessibility of unseen pair interactions than matched-width fixed and non-shared alternatives, without using the unseen-pair targets during pretraining or model selection.

If this fails, determine whether the bottleneck is insufficient observation signal, function-class misspecification, imperfect disentanglement, or simply that fixed features are already sufficient.

The aim is not to invent another regularizer for its own sake. It is to establish whether learning reusable nonlinear functions from self-supervised observations provides a genuine capability beyond DSReg and fixed interaction expansions.