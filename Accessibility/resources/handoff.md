# Agent implementation handoff: JEPA representation structure and interaction accessibility

**Status:** Implementation plan, 21 November 2026. The analyses cited below contain mathematically derived results and experiments on *constructed* representations. **No encoder trained with JEPA has yet been evaluated in those studies.** Do not report the new learned-encoder experiments as completed until you run them.

## 0. Goal and reference materials

Our research goal is a feasible, falsifiable wedge into **what makes a good representation**. In particular: do JEPA losses preserve latent factors in a form that makes **their interactions inexpensive to read out**? We want to separate three different claims: (A) objective choice changes representation accessibility, (B) recovering factor axes makes *sparse* interaction tasks cheaper to learn, and (C) higher-order observation-feature statistics can recover axes that first-order dependency support cannot distinguish.

**Read and execute the existing material before extending it:**

- [Latest research note: objectives, axes, interactions](https://chatgpt.com/library?file_id=libfile_fde3_f-d1aa9d9c10308191bbbe0cb3a1f0dd64_1c6a01693a9081919ace0e18572d83e8&account_id=personal) — definitions, assumptions, results, controls, numeric baselines.
- [Reproduction archive for the latest note](https://chatgpt.com/library?file_id=libfile_fde3_f-c1a0e9ae352481918aab8422400bfffb_1c6a01693a9081919ace0e18572d83e8&account_id=personal) — scripts, saved results and derivations for existing synthetic checks.
- [Earlier three-direction note](https://chatgpt.com/library?file_id=libfile_fde3_f-6218ef9481dc819196dde9022de3e50b_1c6a01693a9081919ace0e18572d83e8&account_id=personal) and [earlier reproduction archive](https://chatgpt.com/library?file_id=libfile_fde3_f-505facde76348191ac03e82e5cacbe39_1c6a01693a9081919ace0e18572d83e8&account_id=personal).

The archive is the source of truth for previously completed synthetic simulations. **Do not silently replace its configuration or numbers with the proposed learned-encoder settings below.** If you cannot open it, report that blocker and make your new reproduction independently labeled.

**Constraints:** static paired augmented views; no temporal prediction; no latent-factor labels, masks, or interventions in unsupervised training or axis recovery. Ground-truth latents *are* available for synthetic evaluation and for generating downstream labels *after* pretraining. Avoid any argument relying on bad optimization, weak gradients, an imperfect SIGReg sampler, or collapsed covariance. Evaluate population-style held-out objectives, not only training loss.

## 1. Required deliverables

1. A single reproducible Python/PyTorch repository with pinned dependency versions, config files, command-line entry points, and seeds.
2. `reproduction/`: independent recreation of **existing** synthetic results from the archive, with a comparison to archived JSON and failure logs.
3. `learned_jepa/`: actual neural encoders trained using two-view objectives, rather than hand-coded Gaussian-preserving maps.
4. `axis_recovery/`: no recovery, oracle rotation (evaluation-only), DSReg (if official code can be run), raw one-matrix moment, raw joint moments, residualized one-matrix moment, residualized joint moments.
5. `probes/`: all readout families and label budgets described below; evaluate on fresh examples.
6. Figures and CSV/JSON tables, mean and variability across seeds, a concise report stating which of A/B/C was supported or falsified, and a section detailing assumption violations and failure cases.

Suggested directory structure: `configs/`, `src/data.py`, `src/objectives.py`, `src/models.py`, `src/moments.py`, `src/diagonalize.py`, `src/probes.py`, `scripts/reproduce_prior.py`, `scripts/train_encoders.py`, `scripts/recover_axes.py`, `scripts/evaluate_probes.py`, `tests/`, `results/`, `README.md`.

## 2. Phase 0: reproduce the completed synthetic checks first

Run the companion ZIP's scripts *unaltered* and compare saved results before doing anything learned. Reference checks from the note:

| Prior constructed-representation experiment | Reference check (not a learned JEPA result) |
|---|---|
| A: Gaussian-preserving warp; correlations `(0.9, 0.1)` | Quadratic coefficient of the deformation in maximized direct alignment score `+0.6100`; optimal nonlinear-predictor score `+0.4903`; full cross-view logdet score `-3.6934` |
| B: dimension 64, 48 labels, 100 repetitions | Mean excess MSE approximately `0.01826` aligned one-term predictor, `1.37851` rotated one-term predictor, `0.85977` for dense ridge in either basis |
| C: dimension 8, 10,000 examples, 12 repetitions, cubic observation mechanism | Mean pair-product errors approximately `0.75396` (raw one contraction), `0.10317` (raw joint), `0.37287` (residualized one), `0.01445` (residualized joint) |
| C: same but nonpolynomial mechanism | `1.13971`, `0.76447`, `0.36347`, `0.00666`, respectively |

Check original scripts/seeds/definitions to determine exact matching tolerances. The numbers alone are not an adequate specification. Store actual rerun outcomes and differences. Do not tune parameters on held-out test metrics to reproduce these numbers.

## 3. Phase 1: learn encoders on static two-view synthetic data (A)

### Controlled paired-view distribution

For each example, draw independently

\[
S\sim N(0,I_d),\quad E^{(1)},E^{(2)}\sim N(0,I_d),\quad
Z^{(v)}=\sqrt{\rho}\odot S+\sqrt{1-\rho}\odot E^{(v)},\quad v=1,2.
\]

Here `rho` is a vector with entries strictly between zero and one. Each view is marginally standard Gaussian; its coordinatewise cross-view correlation is `rho`. Start with `d=2`, `rho=(0.9,0.1)` to match the analytic setting; extend to `d=8`, varying the correlation spectrum. **The view-specific Z^(v), rather than S, are the factors of the Gaussian-channel theorem.** If also evaluating shared S recovery, report it separately (it cannot generally be recovered perfectly from one noisy view).

Use two observation conditions:

- **Gaussian input control:** `X^(v)=Z^(v)`. This isolates objective behavior from decoder/renderer estimation.
- **Nonlinear observation:** `X^(v)=g(Z^(v))`, where `g(z)=(Az, t(z))`, `A` is a fixed dense full-column-rank matrix, and `t` is the additive-plus-pairwise anchor defined in Phase 3. This is injective by construction.

Choose a deterministic train/validation/test generation procedure with **disjoint sampled latent pairs**. Predefine random seeds and store `A`, `rho`, and the generator parameters. Do not use latent coordinates as inputs to a nonlinear renderer experiment except through `X`.

### Methods

Use the **same encoder architecture, dimensionality d, compute budget, and optimizer** for all approaches; include a *linear encoder* and a nonlinear MLP. Choose and publish concrete training settings (e.g. an MLP with 3 hidden layers of width 256, AdamW, 5 independent seeds, 100k steps, batch size 1,024; these are **proposed starting defaults**, not settings from the prior archive). Check convergence using independent held-out estimates, and show more than one initialization.

1. **Alignment + SIGReg (LeJEPA-style control):** minimize paired-view mean-squared discrepancy plus the standard-Gaussian projected characteristic-function discrepancy on each view. Follow the original LeJEPA normalization/implementation and distinguish its exact objective from any approximation.
2. **Full cross-view logdet objective:** maximize `J(C)=-1/2 log det(I-C C^T)` using cross-covariance `C` between centered, whitened outputs, with the **same marginal regularization** used in method 1. Ensure singular values of empirical `C` remain below 1; log any clipping/shrinkage and compare unmodified held-out values.
3. **Optimal-linear-prediction baseline**, or carefully trained linear prediction head, under the same marginal constraint.
4. **Analytic identity and Gaussian-preserving-warp oracles** on the direct-Gaussian input control, without training. Use these to verify that evaluation code detects the theoretical differences.

Important: the theorem for full logdet assumes *exact* standard Gaussian marginals and a globally optimized population objective. Training with finite SIGReg and a neural net does **not** inherit that theorem automatically. Report empirical constraint violations rather than saying the theorem is verified.

### Measurements

- Held-out alignment, empirical logdet score, mean/covariance, sliced Gaussian-discrepancy estimates using **fresh** random directions, and output rank.
- For each view independently, supervised-evaluation-only best linear probe error for each `Z_i^(v)` and best **quadratic** probe error for every `Z_i^(v) Z_j^(v)` (fit probes on separate labeled evaluation splits, not the pretraining data).
- At least one flexible nonlinear probe to separate loss of information from limited readout expressivity.
- Critically, compare models at **matched marginal-Gaussianity and covariance quality**; otherwise differences may only reflect a failed anti-collapse constraint.

**Falsifiable A prediction:** at anisotropic correlations, ordinary alignment can favor harder low-degree access; the full logdet score should resist that particular deformation under the stated model. A null or opposite learned-encoder result must be reported, not explained away as bad optimization without diagnostic evidence.

## 4. Phase 2: interaction label-efficiency (B)

Use frozen representations from Phase 1 and constructed baselines `U=Z`, `U=QZ` with random Haar `Q`, and `U=\hat Q Z` from Phase 3. All interaction labels are generated *only after* SSL training and axis recovery, from fresh held-out factors.

### Two evaluation tasks—do not conflate them

1. **Known first factor (sharp theorem setting):** dimension `d=64` initially, supervised target `Y=G V_j + eps`, with independent `G~N(0,1)`, `V~N(0,I_{d-1})`, `eps~N(0,1)`, and unknown index/sign of the second factor; the learner is given access to `G`. This is the setup for the `O(log d)` versus `Omega(d)` sample-complexity theorem. Test label budgets `n=16,24,32,48,64,96,128,256,512`; run 100 repetitions where computationally feasible.
2. **Unknown interaction pair (more realistic):** choose `(i,j)` only after representation training; target `Y=Z_i Z_j+eps`. Do not grant the learner `G` or the true pair. Use the same label budgets and report any degradation compared with task 1. The theorem's finite constants **do not automatically extend** to this task.

Use the *same supervised examples and noise realizations* for all representation conditions. Evaluate (a) one-term sparse quadratic selection and least squares, (b) s-term sparse quadratic, (c) coordinate-limited readouts, (d) dense ridge on **all** quadratic terms, and (e) rank-two bilinear predictor `(a^T U)(b^T U)` (or an explicit corresponding quadratic-form baseline). Tune all models on separate validation labels with identical budgets. Show **excess risk** subtracting label-noise variance where the model permits.

**Mandatory control:** an isotropic dense linear/bilinear learner must not be advertised as benefiting from a *pure rotation* if its hypothesis class and fitting procedure are rotation-equivariant; verify invariance numerically. Rotate supervised labels and features consistently. Plot error vs number of labels, plus number of accessed coordinates/terms/parameters.

**Falsifiable B prediction:** recovered axes make sparse or coordinate-limited interaction predictors more label-efficient; they need not help dense rotation-equivariant predictors. Measure whether downstream gains actually track measured axis error.

## 5. Phase 3: higher-order unlabeled axis recovery (C)

### Model and anchor

For the oracle experiment, construct `U=QZ` with `Z~N(0,I_d)` and a fresh random Haar `Q`. Observed scalar anchor `t=a^T X` is a function of the *observations*, not a latent label:

\[
t(Z)=\sum_i g_i(Z_i)+\sum_{i<j}b_{ij}Z_iZ_j.
\]

Use cubic mechanisms `g_i(z)=z+beta_i (z^3-3z)` with `beta_i` spanning `[0.12,0.24]`, and separately nonpolynomial mechanisms `g_i(z)=z+a_i sin(2z)` with `a_i` spanning `[0.2,0.4]`. To ensure faithful reproduction of the earlier numbers, recover the **exact** choices of `b_ij`, dimension, and seeds from the archived scripts. The second observation condition is `X=(Az,t(Z))` with dense full-rank `A`, making first-order dependency footprints non-distinct while preserving observable nonlinear identification information.

### Estimator

Given centered, whitened frozen code `U` and a fixed vector `v`, compute

\[
M_v=\mathbb E\left[t\left((v^TU)(UU^T-I)-Uv^T-vU^T\right)\right].
\]

Estimate these matrices from unlabeled `(X,U)` samples. Build **all coordinate contractions** `v=e_k` for `d<=8`, plus a scalability ablation with `O(log d)` independent Gaussian contractions. Estimate an orthogonal `Qhat` by joint diagonalization: minimize the **sum** of squared off-diagonal entries across the contraction matrices. Record objective and convergence/restarts; a single matrix can always be diagonalized and is **not** a meaningful certificate.

For the *residualized* version, fit a degree-2 polynomial regression `q(U)` to `t` on fold A, use `t-q(U)` to estimate moment matrices on disjoint fold B, swap folds and average. Train, model selection, moment estimation, and held-out diagonalization diagnostics must use separate folds to avoid leakage. Cross-fitting is necessary for the clean control-variate interpretation.

Methods: (i) no recovery, (ii) oracle true axes for upper-bound evaluation, (iii) one raw contraction, (iv) raw joint contractions, (v) one residualized contraction, (vi) residualized joint contractions, (vii) DSReg's available implementation or a clearly flagged reimplementation. Match samples and tune using **unlabeled held-out** criteria; factor labels are for evaluation only. Try no-cubic-signal and repeated-profile controls, and deliberately add a mixed **quartic** term that the cubic moment test cannot detect. Robust median-of-means should be a *separate* heavy-tail ablation, not the default.

At fixed `d=8, N=10,000`, reproduce the archive before trying a new setup. In learned-encoder trials, the premise `U=QZ` is **not guaranteed**. Report best orthogonal alignment error for diagnosis only, non-Gaussianity, and held-out joint-diagonalization residual; do not interpret failure as a defective optimizer if the model premise is violated.

**Falsifiable C prediction:** where a faithful rotated Gaussian code and discriminating cubic observation anchors exist, cross-fitted joint moments recover axes and improve sparse interaction accessibility. It should explicitly fail or become ambiguous when those conditions do not hold.

## 6. Primary end-to-end test (the genuinely unrun experiment)

For each objective in Phase 1, freeze the learned encoder. On **unlabeled** disjoint observations, run axis recovery methods from Phase 3. Then generate **fresh** downstream factor-product labels from disjoint examples and run Phase 2 sparse, coordinate-limited and dense probes.

Make one table/plot for each stage:

1. **Objective -> accessibility:** held-out self-supervised loss, marginal distribution quality, primitive linear errors, product quadratic errors.
2. **Frozen code -> axes:** estimated orthogonal alignment (evaluation only), held-out moment residual, and pair-product oracle reconstruction error.
3. **Axes -> efficiency:** test error vs labeled sample size for sparse and dense probes.
4. **Negative controls:** fixed analytic Gaussian warp, arbitrary Haar rotation (dense-control invariance), missing cubic signal, quartic cross interaction, view-correlation sweep, and deliberately weak observation anchors.

Report a fully specified JSON config and deterministic seeds for every run. Include compute/optimization information and confidence intervals. Use the *same* pretraining checkpoints and sampled downstream labels to compare recovery methods. Separate **existing reproduced results**, **new learned-JEPA results**, and **theoretical predictions** in every summary.

### Decision rule

The project is promising if we see a repeatable objective-dependent accessibility difference **at comparable Gaussianity**, a factor-axis recovery method that works from *learned* codes rather than only oracle rotations, and a statistically meaningful label-saving benefit for sparse interaction probes **without falsely claiming it for rotation-equivariant dense probes**. Any failure of one link is a scientific result; identify the broken assumption and report it precisely.

## 7. Definition of done / agent instructions

- First return a brief audit of the archive (file list, runnable commands, any missing dependencies). Do not claim results before successful execution.
- Keep original synthetic reproduction and new learned-encoder experiments in **separate** directories and reports.
- Implement unit tests for: Gaussian-channel pair correlations, orthogonal rotation generation; Hermite orthogonality; quadratic-control cross-fitting; exact-moment diagonalization under `QZ`; dense rotation-invariance; and quartic-blindness of cubic diagnostic.
- Do **not** use ground-truth latent coordinates or the evaluation-only signed permutation to choose a recovery hyperparameter, select an encoder checkpoint, or tune the unlabeled estimator.
- Deliver runnable commands, all configs, numerical tables with uncertainty intervals, figures, and a 1-page conclusions report. Clearly label any non-run experiment, missing baseline, or conditional theorem.
- Prioritize getting a working `d=2`/`d=8` Gaussian-view pilot and a fully frozen-code recovery-to-probe evaluation before increasing model size or training on natural images.
