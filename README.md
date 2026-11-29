# Beyond Isotropic Gaussianity: Representation Geometry, Dependence, and Compositionality

*Research discussion notes — November 29, 2026*

## 1. The central question

**What distribution should self-supervised representations follow, and how does this choice influence the structure of the information they learn?**

LeJEPA motivates isotropic Gaussian embeddings through downstream prediction guarantees. SPHERE-JEPA instead studies uniform distributions on hyperspheres. More recently, PolarReg argues that full Gaussianity imposes unnecessary independence constraints.

Our discussions suggest a broader research direction:

**Rather than treating representation regularization solely as a mechanism for preventing collapse, we should study how its distributional assumptions influence the usefulness, modularity, and compositionality of learned representations.**

In particular, three ideas emerged:

1. **Blockwise Gaussianization:** Enforce Gaussianity within blocks while allowing arbitrary relationships between blocks.
2. **PolarReg and spherical regularization:** Separate the distribution of embedding directions from their magnitudes, retaining useful flexibility.
3. **Hypercube regularization:** Explore whether a distribution that privileges coordinate axes encourages more modular or factorized representations.

These are not necessarily competing approaches. They explore different ways of relaxing or replacing the isotropic Gaussian assumption.

---

## 2. Connection to our original research objectives

Our research originally started with a question about compositionality in JEPA representations.

A representation is useful not merely because it preserves information, but because that information can be **accessed, manipulated, and recombined through simple reusable operations**.

For example, suppose observations are generated from underlying factors \(a,b,c\).

A useful compositional representation might make the factors accessible and support simple operations that combine them, generalizing to combinations not observed during training.

Our working definition has been that a shared composer \(C\) should satisfy

\[
f(x_1\oplus\cdots\oplus x_k)
\approx C(f(x_1),\ldots,f(x_k)),
\]

including on previously unseen combinations.

This motivated several earlier research ideas:

- **Disentanglement:** Can a representation separate or recover individual generative factors?
- **Interaction accessibility:** Can simple downstream predictors recover combinations such as \(ab\), without having to learn multiplication from scratch?
- **Interaction stability:** Can interactions between learned features remain consistent across augmented views?
- **Reusable structure:** Can the same learned primitives and operations support multiple downstream tasks and unseen combinations?

Our proposed interaction head, which constructs features such as \(q_i(Z_i)q_j(Z_j)\), directly addresses the accessibility question.

The newer geometric ideas approach the same problem from a different direction:

**Could the distribution imposed during self-supervised training itself encourage representations that are easier to decompose and compose?**

This is a more fundamental question than designing a particular downstream interaction head.

Our desired properties remain task-agnostic during representation learning. We do not want to require latent-factor labels, known primitives, or supervised composition examples.

## 3. Starting point: Why SIGReg targets isotropic Gaussianity

LeJEPA proposes that embeddings follow

\[
Z\sim\mathcal N(0,I_d).
\]

This provides several attractive properties:

- Zero mean and identity covariance.
- No preferred direction under orthogonal rotations.
- No degenerate variance directions.
- A mathematically tractable distribution for downstream risk analysis.

SIGReg attempts to achieve this target by applying statistical tests to random one-dimensional projections.

However, two questions arise.

**First: Can SIGReg reliably enforce its desired distribution?**

In high dimensions, random projections may appear approximately Gaussian even when the full distribution is not. The recent PolarReg paper provides evidence of practical weaknesses in SIGReg's distribution-matching mechanism.

This connects to our earlier interest in whether random slicing can fail to detect structured deviations from Gaussianity.

**Second: Is the full isotropic Gaussian distribution necessary?**

The motivation for Gaussianity depends on particular assumptions about the downstream prediction problem.

A representation useful for compositional operations, relational reasoning, or factor reuse may have different desirable properties.

Importantly, a Gaussian representation can still encode complicated nonlinear information. Gaussianity does not mathematically prohibit composition.

The question is whether imposing Gaussianity creates an inductive bias that makes certain useful structures easier or harder to learn and access.

---

## 4. Blockwise Gaussianization: Relaxing dependence constraints

Our first proposal was to divide the embedding into blocks:

\[
Z=(Z_1,\ldots,Z_B),
\]

and require

\[
Z_j\sim\mathcal N(0,I_b)
\]

for every block \(j\).

Crucially, **we place no constraints on dependencies between different blocks**.

This deliberately weakens the global Gaussian contract.

### 4.1 Motivation

Under full isotropic Gaussianity, coordinates are jointly Gaussian and independent.

Under blockwise Gaussianity, each block retains the desired Gaussian distribution, but the joint distribution can contain arbitrary dependencies.

For example,

\[
Z=(G,G),\qquad G\sim\mathcal N(0,I_b)
\]

perfectly satisfies the blockwise constraints.

Although the global representation has fewer independent directions, this is explicitly permitted by our construction.

**This freedom is a design choice, not a defect that our method must eliminate.**

The hope is that relaxing global constraints might allow representations to encode relationships and interactions that are useful for downstream computation.

### 4.2 Blockwise Gaussianity plus a covariance penalty

We also studied a middle ground:

- Require each block to be Gaussian.
- Encourage all cross-block covariances to be zero.
- Continue allowing higher-order dependencies between blocks.

If the covariance penalty is satisfied exactly, the full representation has identity covariance.

But it need not be jointly Gaussian.

Our synthetic example makes this clear:

\[
V=S\rho U+\sqrt{1-\rho^2}W,
\]

where \(U,W\) are independent standard Gaussian vectors and \(S\) is an independent, uniformly random sign.

Both \(U\) and \(V\) have standard Gaussian distributions, and

\[
\operatorname{Cov}(U,V)=0.
\]

Nevertheless, their joint distribution retains information about \(S\), accessible through interactions such as \(U^\top V\).

This shows that **second-order isotropy does not rule out higher-order dependence**.

It also offers an intriguing middle ground between unconstrained blockwise dependence and full isotropic Gaussianity.

### 4.3 What our preliminary results suggest

In our earlier synthetic \(S\)-prediction experiment, blockwise Gaussianization with a strong covariance penalty produced:

| Method | Linear probe | Quadratic probe |
|---|---:|---:|
| Full SIGReg | 50.31% | 84.10% |
| Pure blockwise SIGReg | 54.96% | 66.38% |
| Blockwise + covariance penalty | 54.58% | 83.26% |
| Global moment matching | 53.54% | 83.74% |

These results suggest that restricting second-order dependencies while retaining higher-order flexibility may be promising.

However, the target \(S\) was deliberately chosen to depend on cross-block relationships, and the comparison involved only a few seeds.

Furthermore, global moment matching performed similarly.

Therefore, the results motivate broader experiments rather than establishing an advantage for blockwise Gaussianization.

The important future question is whether blockwise regularization improves **general downstream utility and reusable interactions**, rather than performance on a single constructed target.

## 5. SPHERE-JEPA and PolarReg: A different relaxation

An isotropic Gaussian vector admits the decomposition

\[
Z=RU,\qquad R=\|Z\|,\quad U=\frac{Z}{\|Z\|}.
\]

Its radius and direction satisfy

\[
R\sim\chi_d,\qquad U\sim\operatorname{Unif}(S^{d-1}),
\]

and, importantly,

\[
R\perp U.
\]

This decomposition reveals that full Gaussianity contains several distinct assumptions.

### 5.1 SPHERE-JEPA

SPHERE-JEPA studies uniform distributions on the hypersphere.

Its representation geometry uses unit-normalized embeddings, with directions encouraged to spread uniformly across the sphere.

This is attractive because:

- Uniformity discourages concentration into a restricted set of directions.
- Rotational symmetry avoids favoring a particular coordinate direction.
- The geometry supports theoretical downstream risk analyses on manifolds.

Unlike a Gaussian distribution, points on the unit hypersphere all have the same radius.

SPHERE-JEPA also illustrates an important conceptual lesson: **an optimal representation distribution depends on the setting and assumptions of the downstream risk problem**.

Gaussianity and spherical uniformity need not be contradictory when their theoretical settings differ.

### 5.2 PolarReg

PolarReg takes a different approach.

It retains two Gaussian-inspired marginal distributions:

\[
R\sim\chi_d,\qquad U\sim\operatorname{Unif}(S^{d-1}),
\]

but **does not enforce independence between radius and direction**.

This is its central distinction from full Gaussianity.

The authors argue that alignment can naturally couple embedding magnitude with direction. For example, an encoder may assign smaller magnitudes to observations whose augmented views disagree more strongly.

Forcing radius and direction to be independent may interfere with that behavior.

PolarReg therefore preserves flexibility that full Gaussianity excludes.

Its angular regularizer uses pairwise cosine similarities between normalized embeddings. Rather than forcing every similarity toward zero, it matches the distribution of similarities expected between uniformly random directions on the sphere.

This is a useful distinction: **distributional uniformity is not equivalent to pairwise orthogonality**.

### 5.3 Connection to our blockwise proposal

This is one of the strongest conceptual connections from our discussions.

Both PolarReg and blockwise Gaussianization preserve selected properties of the isotropic Gaussian while relaxing independence constraints.

- **PolarReg:** Preserves prescribed radius and direction marginals, but allows them to be dependent.
- **Blockwise Gaussianization:** Preserves Gaussian block marginals, but allows different blocks to be dependent.

The shared design principle is:

**Choose which marginal distributions are worth enforcing, rather than automatically demanding a particular full joint distribution.**

A subtle but important distinction remains: the two approaches allow different types of dependencies. Neither relaxation automatically implies the other.

This suggests a broader framework in which the desired marginal geometry and permitted dependence structure are separate design decisions.

---

## 6. Hypercube regularization: Breaking rotational symmetry

Our third idea is more speculative, but potentially important.

Both isotropic Gaussian and uniform spherical distributions are rotationally symmetric.

They do not prefer any particular orthogonal coordinate system.

This is attractive for avoiding arbitrary coordinate preferences, but it raises a question:

**If we want representations with distinct, reusable coordinates or components, might deliberately privileging certain axes be useful?**

A hypercube introduces exactly this kind of geometric preference.

### 6.1 Why a hypercube is different

Consider independent binary latent factors

\[
a,b,c\in\{-1,+1\}.
\]

A natural representation is

\[
Z=(a,b,c).
\]

The eight possible latent configurations correspond to the eight vertices of a cube.

Each coordinate has a simple interpretation, and different combinations correspond to different vertices.

Unlike a sphere, a cube is not invariant under arbitrary rotations. Its axes and corners distinguish particular directions.

This suggests a hypothesis:

**A regularizer with hypercube geometry may encourage greater coordinate specialization than a rotationally invariant regularizer.**

### 6.2 Why might embeddings concentrate at vertices?

Suppose embeddings are constrained to

\[
Z_i\in[-1,1]
\]

and we maximize the variance of each centered coordinate.

The maximum possible variance is one, attained when each coordinate takes values \(+1\) and \(-1\) equally often.

Thus, combining bounded coordinates with maximal marginal variance pushes embeddings toward hypercube vertices.

This is different from matching a uniform distribution throughout the hypercube's interior, which does not encourage vertex concentration.

These are two distinct possible regularization objectives.

### 6.3 Does this guarantee recovery of individual factors?

No. This was an important counterexample from our discussion.

Suppose the true factors are \(a,b,c\). Both representations

\[
Z_1=(a,b,c)
\]

and

\[
Z_2=(a,ab,c)
\]

occupy the eight vertices uniformly when the factors are independent fair binary variables.

Yet the second representation mixes two generative factors within one coordinate.

Therefore, even perfect matching to a uniform distribution over hypercube vertices does not guarantee disentanglement.

**Breaking rotational symmetry is not sufficient for identifying the true latent factors.**

It removes one ambiguity while leaving others, including nonlinear invertible transformations that mix factors.

This makes it particularly interesting to consider hypercube geometry together with other constraints, such as modularity of augmentation responses, interaction simplicity, or cross-view stability.

### 6.4 The main research opportunity

The strongest question may not be whether representations literally concentrate at vertices.

Instead:

**Does the geometry of a target distribution influence the modularity and compositional structure of learned representations?**

This shifts the focus away from recovering a specific latent coordinate system and toward learning components that support simple reusable operations.

A categorical or vertex-based representation could be useful for discrete factors, while a continuous hypercube geometry might be more suitable for continuous properties.

Any benefits must be weighed against information loss from excessive discretization.

---

## 7. A unified perspective

The approaches can be understood along two conceptual axes:

1. **What marginal geometry is imposed?**
2. **What dependencies are permitted?**

| Approach | Enforced distributional structure | Deliberately permitted freedom |
|---|---|---|
| Full SIGReg | Joint isotropic Gaussian | No departure from the target joint distribution |
| SPHERE-JEPA | Uniform directions on a unit sphere | Non-Gaussian geometry on the sphere |
| PolarReg | Gaussian radial marginal; uniform angular marginal | Radius–direction dependence |
| Blockwise SIGReg | Isotropic Gaussian distribution within each block | Arbitrary cross-block dependence |
| Blockwise + covariance penalty | Gaussian blocks; zero cross-block covariance | Higher-order cross-block dependence |
| Hypercube / vertex regularization | Coordinate-bounded or discrete coordinate geometry | Depends on the exact target and additional constraints |

These methods differ in what they constrain, but share an important philosophical question:

**Which distributional properties are genuinely helpful for representation learning, and which are unnecessary restrictions?**

For our work, the more specific question is whether those choices change the accessibility and reusability of compositional structure.

### Distributional properties versus compositional properties

We should be careful not to equate these two categories.

A distributional regularizer can establish properties such as Gaussian marginals, uniform directions, or bounded coordinates.

Compositionality is different: it concerns how representations encode factors and how simple operations can recombine them.

A representation can perfectly satisfy a distributional contract and still fail to be compositional.

Conversely, a useful compositional representation need not follow any one of these canonical distributions.

The meaningful research opportunity is to establish **connections between the geometry imposed during training and the algebraic structure that emerges afterward**.

## 8. Connection to our interaction and stability regularizers

Our earlier work on quadratic and higher-order interaction stability provides a potentially useful bridge.

The intuition was that if an interaction between representation coordinates is useful, it might be desirable for that interaction to remain consistent across augmented views.

For example, we considered stabilizing products and squares of embedding coordinates rather than only the coordinates themselves.

This encourages regularity at the level of relationships between features.

It is complementary to choosing a target distribution:

- A geometry regularizer determines which embedding distributions are encouraged.
- An interaction-stability regularizer determines which relationships should be consistent across views.
- A compositional evaluation determines whether the resulting relationships can be reused in new combinations.

In particular, a hypercube prior may encourage axis-aligned structure without identifying the correct factors. Interaction stability or modular augmentation responses might supply a complementary bias toward useful components.

Similarly, blockwise Gaussianization permits cross-block interactions, but does not by itself guarantee that they are stable, useful, or compositional.

This is where our earlier objectives can become especially relevant.

## 9. What would make this research convincing?

The project should not stop at demonstrating that different distributional constraints permit different mathematical constructions. Much of that is already known.

The goal should be to establish whether those differences produce useful representation-learning behavior.

I would organize experiments into three complementary directions.

### Experiment A: Does each regularizer satisfy its intended contract?

Train comparable self-supervised encoders on controlled synthetic distributions, varying representation dimensionality and training resources.

Measure:

- Within-block Gaussianity for blockwise SIGReg.
- Full Gaussianity for full SIGReg.
- Radial and angular distribution matching for PolarReg.
- Coordinate or vertex distribution matching for hypercube regularization.
- Alignment quality for every method.

Covariance heatmaps offer an interpretable visualization, but covariance alone cannot establish Gaussianity.

For blockwise SIGReg, cross-block correlations are permitted and should not count as contract violations.

This experiment characterizes how reliably each objective imposes its desired distribution, especially as dimensionality increases.

### Experiment B: Does geometry influence compositionality?

Use synthetic observations with multiple independently varying factors and hold out selected factor combinations.

Train encoders without using the factor labels.

Then evaluate:

- Accessibility of individual factors.
- Accessibility of pairwise and higher-order interactions.
- Performance on previously unseen factor combinations.
- Whether a simple shared composer generalizes across combinations.
- Whether the learned components are modular or stable across views.

Include controls for nonlinear mixing of the factors, so that simply occupying distinct coordinates cannot be mistaken for meaningful factor recovery.

The objective is not necessarily to maximize one linear-probe score. It is to identify structures supporting **systematic reuse and recombination**.

### Experiment C: Do benefits transfer to real downstream tasks?

Train comparable models on an established image dataset.

Evaluate frozen representations using:

- Standard linear probes.
- Nonlinear or interaction-aware probes.
- Few-label downstream learning.
- Retrieval or other representation-reuse tasks.

This tests whether the structural differences observed synthetically translate into practical advantages.

Importantly, it is acceptable for one method to trade some linear-probe accuracy for stronger evidence of reusable compositional structure.

For fair comparisons, we should hold architecture, augmentations, optimization budget, and evaluation protocol fixed wherever possible, and report results across multiple seeds.

## 10. What we know versus what remains speculative

**Established or directly demonstrated:**

- Full isotropic Gaussianity implies isotropic Gaussianity of each block.
- Blockwise Gaussianity permits arbitrary cross-block dependence.
- Zero global covariance does not imply joint Gaussianity.
- PolarReg and blockwise Gaussianization relax different independence requirements.
- Uniform spherical and Gaussian distributions are rotationally invariant.
- Hypercube geometry distinguishes coordinate axes.
- Uniform vertex occupancy does not identify individual generative factors.

**Our research hypotheses:**

- Relaxing global Gaussianity may improve the accessibility of useful interactions.
- Blockwise constraints may be easier to satisfy reliably at high embedding dimensions under finite training resources.
- Preserving selected dependencies may benefit compositional reuse.
- Non-rotationally-invariant geometry may encourage coordinate specialization or modular structure.
- Combining geometric priors with interaction stability may yield stronger compositional behavior than either alone.

These remain empirical and theoretical questions, not established conclusions.

---

## 11. Possible overarching research direction

A useful way of framing this work is:

**Representation geometry as an inductive bias for compositional learning.**

Rather than asking only whether a representation avoids collapse, we ask:

*How does the chosen distributional regularizer affect the organization, accessibility, and reuse of information?*

This gives us a coherent research progression:

**First**, characterize which parts of the isotropic Gaussian contract are truly necessary.

**Second**, study alternative or relaxed contracts, including blockwise Gaussianity, polar constraints, and coordinate-aligned distributions.

**Third**, connect these distributional choices to emergent structure: modularity, interaction accessibility, and systematic composition.

**Finally**, investigate whether those relationships can be characterized theoretically and demonstrated on realistic benchmarks.

One potential contribution would be a general framework for selecting marginal geometry and permitted dependencies independently, accompanied by concrete evidence that some choices better support reuse and composition.

The most compelling outcome would not simply be a different anti-collapse regularizer.

It would be an explanation of **why particular representation geometries make certain kinds of downstream computation easier**, together with an objective that encourages those properties during self-supervised learning.

## References and related work

- Balestriero & LeCun (2025), [*LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*](https://arxiv.org/abs/2511.08544).
- Nicollier et al. (2026), [*SPHERE-JEPA: Spherical Prediction with Homogeneous Embeddings*](https://arxiv.org/abs/2605.26900).
- Das & Chaudhari (2026), [*LeJEPA Features Are Not Isotropic, and Should Not Be*](https://arxiv.org/abs/2611.31216) — introduces PolarReg.
- Our prior JEPA compositionality, interaction-head, interaction-stability, and blockwise Gaussianization discussions and experiments.

*Status: Exploratory research synthesis. The mathematical distinctions are established where indicated; the proposed connections to compositionality remain hypotheses to investigate.*
