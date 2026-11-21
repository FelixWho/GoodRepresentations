# A plain-language guide to the papers

These four papers study how a model can learn useful features without being
given labels. They share a concern: making two views of the same object agree
is easy if the model throws away all the information. How do we encourage
agreement while keeping a useful representation?

This guide summarizes the local PDFs as read on 29 October 2026. References
below use PDF page numbers. It explains the authors' ideas and evidence;
the final section connects them to this repository.

## Additional resource: BroJEPA

[BroJEPA.pdf](BroJEPA.pdf) was supplied by the user and added on November 21,
2026 as a source of research inspiration. It has not been independently reviewed
for this repository and is not included in the four-paper synthesis below.
Use it to generate hypotheses and identify related work; verify its assumptions,
proofs, experimental methods, and novelty claims before relying on its conclusions.

## The problem they share

Imagine showing a model two different crops of a photograph of a dog. We want
both crops to produce similar lists of numbers, because they show the same
underlying object. That list is the **representation**, also called an
**embedding**. The model that produces it is the **encoder**.

There is an easy shortcut: return the same list for every image. The two crops
now agree perfectly, but the representation cannot distinguish a dog from a
car. This is **complete collapse**. A subtler failure is **dimensional
collapse**: the model still distinguishes some things, but uses only a small
part of the space available to it.

These methods combine pressure for views to agree, called **alignment** or
**invariance**, with a **regularizer**: an additional training penalty that
encourages the representations to stay spread out. Much of the disagreement
between the papers concerns how to measure that spread and what it actually
guarantees.

Some results describe a **population objective**: the ideal loss with exact
averages over the underlying data distribution. Actual training estimates
that loss from a **batch**, a small group of examples at a time. An
**optimizer** then uses the loss's gradients, or directions of improvement,
to adjust the model. These distinctions matter throughout the papers.

| Paper | Main question | Central idea |
|---|---|---|
| [LeJEPA](LeJEPA.pdf) | Can a simple, principled training rule produce useful representations? | Make views agree and encourage the overall representation cloud to look Gaussian. |
| [KerJEPA](KerJEPA.pdf) | What mathematical family does that Gaussian-matching rule belong to? | SIGReg is a particular kernel-based distribution comparison, which opens up other choices. |
| [VISReg](VISReg.pdf) | Can the regularizer give a stronger corrective signal when features nearly collapse? | Control the cloud's size and its shape separately. |
| [Shared Gaussianization](SharedGaussianization.pdf) | How much does Gaussian matching tell us about contrastive learning and retained information? | It can certify closeness to an ideal solution while still rewarding unwanted variation away from that solution. |

## LeJEPA: a simple recipe for learning representations

**Full title:** *LeJEPA: Provable and Scalable Self-Supervised Learning Without
the Heuristics*, by Randall Balestriero and Yann LeCun.

The paper proposes a target for the geometry of learned representations:
an **isotropic Gaussian**. Picture a roughly spherical cloud of points, dense
near its center and thinner toward its edges, with the same spread in every
direction. The authors argue that this geometry is favorable for several
ways of learning a prediction task on top of the representation. Their
analysis considers particular prediction rules and assumptions, including
constraints on the overall spread of the cloud.
([§3, pp. 5–6](LeJEPA.pdf#page=5))

Here, **Gaussian describes the desired distribution of the learned codes**.
It does not mean the input images must be Gaussian, or that the encoder must
be linear. The paper trains neural networks on images. The synthetic Gaussian
data and linear encoder used in this repository are our controlled model for
studying the objective.

Checking the full shape of a cloud in hundreds of dimensions is difficult.
The paper's regularizer, **SIGReg**, looks at one-dimensional projections
instead. Imagine shining a light on the cloud from many random angles and
checking its shadows. Each shadow should have the familiar bell-shaped
Gaussian distribution. SIGReg uses a statistical comparison called the
Epps–Pulley test, with fresh random directions during training. This lets it
check more than just the average and variance without explicitly comparing
every pair of examples.
([§4, pp. 6–11](LeJEPA.pdf#page=6))

**LeJEPA is the complete training recipe; SIGReg is its regularizer.** The
complete loss rewards agreement between views and penalizes departures from
the Gaussian target. Its core recipe does not require a separate teacher
network or predictor to keep training stable. The experiments test many
network architectures, image datasets, and settings, including learning on
specialized data such as galaxy images.
([§5, pp. 11–12](LeJEPA.pdf#page=11);
[§6, pp. 12–18](LeJEPA.pdf#page=12))

The important qualification is that a desirable target distribution and a
practical loss for approaching it are different things. The theoretical
results have assumptions; the experiments establish performance in the
settings tested. They should not be read as an unconditional guarantee that
every useful input factor survives every possible balance of alignment and
regularization.

## KerJEPA: understand the ruler used to compare distributions

**Full title:** *KerJEPA: Kernel Discrepancies for Euclidean Self-Supervised
Learning*, by Eric Zimmermann, Harley Wiltzer, Justin Szeto,
David Alvarez-Melis, and Lester Mackey.

KerJEPA asks what SIGReg is really measuring. Its answer connects SIGReg to
a larger family of tools for comparing distributions. A **kernel** is a rule
for measuring similarity between two points. **Maximum Mean Discrepancy
(MMD)** uses averages of those similarities to judge whether two clouds of
points have the same distribution. Different kernels act like different
rulers: they are sensitive to different kinds of mismatch.
([§3.1, p. 3](KerJEPA.pdf#page=3))

The key result is that, after averaging over all projection directions,
SIGReg is exactly an MMD with a particular kernel. Although SIGReg's
one-dimensional test corresponds to a Gaussian kernel, the resulting
high-dimensional kernel is different: its behavior depends on the dimension,
and its similarity decays more slowly with distance. This is the paper that
places SIGReg inside a broader family of kernel methods.
([§3.4, p. 4](KerJEPA.pdf#page=4);
[Theorem 1, pp. 4–5](KerJEPA.pdf#page=4))

That connection creates several choices. We can change the similarity rule,
change the target distribution, or change how the discrepancy is computed.
In particular, the paper derives a way to average over directions
analytically, avoiding noise from drawing a finite set of random directions.
Its practical implementation uses a high-dimensional approximation to the
resulting kernel. This exchanges some of SIGReg's computational advantages
for other statistical and computational trade-offs.
([§4, pp. 4–6](KerJEPA.pdf#page=4))

The experiments compare these choices and train image models at scale.
Several alternatives perform well, and Gaussian and Laplace targets give
similar results in some comparisons. The authors leave open how much of the
benefit comes from the final geometry versus the way the loss guides
learning. The training recipe in this local version also uses target
standardization and, for its ImageNet experiments, a moving-average teacher.
Its empirical results therefore involve changes beyond replacing SIGReg's
estimator.
([§§5–6, pp. 6–8](KerJEPA.pdf#page=6);
[§7, p. 9](KerJEPA.pdf#page=9))

For interpreting the result, keep two ideas separate: computing the same
population objective more accurately and choosing a different objective.
Analytically averaging directions does the former; changing the kernel can
do the latter. Finite-batch estimators can also differ in bias. Removing
random-direction noise alone does not establish that the resulting training
rule preserves every useful factor.

## VISReg: separate the cloud's size from its shape

**Full title:** *VISReg: Variance-Invariance-Sketching Regularization for JEPA
training*, by Haiyu Wu, Randall Balestriero, and Morgan Levine.

VISReg focuses on the signal a loss gives to the optimizer. A loss can assign
a poor score to collapsed representations yet give only a weak signal for
moving away from them. The authors show that SIGReg's corrective gradients
can become small when the feature cloud shrinks toward collapse. They also
point out a limitation of the earlier method **VICReg**: controlling variance
and pairwise correlations does not determine the full shape of a
distribution. VISReg and VICReg are different methods.
([§1, pp. 1–2](VISReg.pdf#page=1);
[Figure 2, p. 4](VISReg.pdf#page=4))

VISReg splits the regularizer into three jobs:

- **Scale:** keep the spread of each coordinate near its target, so that the
  representation does not simply shrink away.
- **Shape:** after centering and standardizing the coordinates, inspect
  random one-dimensional projections and make their distributions resemble
  a Gaussian.
- **Center:** keep the average representation near zero.

For the shape check, it sorts the values in each projection and compares
them with positions expected under a Gaussian. Intuitively, it measures how
far the points would need to move to make the shadow bell-shaped. This is a
form of **sliced Wasserstein distance**. The complete training loss also
encourages views of the same object to agree.
([§3.1, pp. 3–5](VISReg.pdf#page=3))

The proposed benefit is that correcting the cloud's size does not have to
depend on the same signal used to correct its shape. The authors report
stronger gradients near collapse in their comparisons, useful results on
imbalanced and specialized datasets, and strong transfer to image domains
different from the training data. Its results vary by benchmark; it does
not win every evaluation.
([Figure 2, p. 4](VISReg.pdf#page=4);
[§3.3, p. 6](VISReg.pdf#page=6);
[§4, pp. 7–9](VISReg.pdf#page=7))

This paper is especially relevant to **how training moves**. Its gradient
analysis and experiments do not by themselves prove that every optimum of
the complete loss retains all shared information. Whether VISReg fixes the
specific selective-suppression effect in this repository would require a
separate comparison.

## Shared Gaussianization: what a good distribution score can miss

**Full title:** *Shared Gaussianization: What Gaussian Regularizers Certify
About Contrastive Learning, and What They Miss*, by Ruoyu Zhao, Yuting Chen,
Jinheng Zhang, Zhehao Zou, and Tong Che.

This paper compares distribution matching with **contrastive learning**.
Contrastive methods encourage two views of the same example to agree while
distinguishing them from views of other examples. The paper studies the
contrastive loss InfoNCE and asks how much a Gaussian-matching score can
certify about it.

The authors define **Shared Gaussianization (SG)**, which differs from
applying SIGReg separately to each view. First, make each view's
representation a unit-length arrow. Average the two arrows, keeping the
midpoint's length. If the arrows agree, the midpoint has full length; if they
disagree, it becomes shorter. Multiply that midpoint by an independent random
radius chosen to match the radius of a standard Gaussian, then test the
resulting distribution for Gaussianity. One test can now detect both
disagreement between views and uneven coverage of directions.
([§3, p. 3](SharedGaussianization.pdf#page=3))

The positive result is that SG has the same ideal solutions as the paper's
population version of InfoNCE: the two views agree, and their shared
directions are uniformly distributed. The paper also proves a quantitative
bound: a sufficiently small SG loss limits how far the idealized contrastive
loss can be from its optimum. This comparison assumes, among other things,
that the two views have the same marginal distribution and considers the
population limit with infinitely many negative examples.
([§4, pp. 3–6](SharedGaussianization.pdf#page=3))

The surprising result is what happens away from that ideal. Suppose the
shared representation is not uniformly spread. Adding a little independent,
view-specific variation can improve its distributional score faster than
it worsens the agreement score built into pure SG. The loss can therefore
reward retaining **nuisance information**: variation that differs between
views, such as independently changed style in the paper's synthetic model.
Theorem 3 establishes this effect along a specified family of random
perturbations, even with exact population expectations.
([§6, especially Theorem 3, p. 7](SharedGaussianization.pdf#page=7))

Adding a separate alignment penalty can make this nuisance locally
unattractive when its weight exceeds the gain from distribution matching.
The authors extend this gain-versus-cost reasoning to LeJEPA. They also
identify a separate finite-batch estimation bias and derive a correction;
that correction does not remove the population-level nuisance preference.
([§5, p. 6](SharedGaussianization.pdf#page=6);
[§6.3, pp. 7–8](SharedGaussianization.pdf#page=7))

Controlled experiments with known content and style variables illustrate the
effect. They also reveal optimization difficulties: training directly with
an SG-based loss does not always find the best value of that same loss.
The evidence here comes from synthetic latent-variable models, and the
alignment condition is local to the perturbations studied. It is not a
general guarantee about large image models.
([§7, pp. 8–9](SharedGaussianization.pdf#page=8);
[§8, pp. 9–10](SharedGaussianization.pdf#page=9))

## What the papers' performance numbers measure

The papers use different evaluation metrics. A training loss and a score on
a later prediction task are not interchangeable. Here are the metrics behind
the comparisons described above:

| Paper | Main reported measures and how to read them |
|---|---|
| LeJEPA | Image classification results include **top-1 accuracy**, the percentage of examples whose highest-scoring predicted class is correct; higher is better. Few-shot results also report classification accuracy, using limited labeled examples. These are percentages, not MSE. ([§6.1, p. 14](LeJEPA.pdf#page=14); [Table 2, p. 16](LeJEPA.pdf#page=16)) |
| KerJEPA | Tables 1–2 report **top-1 accuracy (%)**, higher is better. "Linear" means training a linear classifier on fixed representations; "k-NN" means classifying from neighboring representations. Those describe the evaluation procedure; the score is still accuracy. ([p. 8](KerJEPA.pdf#page=8)) |
| VISReg | Many results report **classification accuracy (%)**, but Table 4 also uses **AUROC** for ChestXRay (0–1, higher is better; 0.5 is chance ranking) and **mean intersection over union (mIoU)** for ADE20K segmentation (percentage overlap between predicted and true pixel regions, averaged across classes; higher is better). Its gradient plots measure the **magnitude of a loss gradient**, not prediction accuracy. ([Figure 2, p. 4](VISReg.pdf#page=4); [Table 4, p. 7](VISReg.pdf#page=7)) |
| Shared Gaussianization | **CKA** is a dimensionless representation-similarity score, with 1 indicating maximal similarity to the reference representation; it is not accuracy. The held-out style probe's **$R^2$** measures how well style can be predicted: 1 is perfect, 0 is the mean-prediction baseline, and negative values are possible. Here higher style $R^2$ means more unwanted style is recoverable. The **SG losses** are custom distributional objectives, lower is better for that loss; Table 1 displays them in units of $10^{-3}$. ([§7 and Table 1, p. 8](SharedGaussianization.pdf#page=8)) |

For example, a displayed SG loss of 1.7 in that table means 0.0017, not 1.7%
accuracy. The SG paper's loss and this repository's alignment-plus-SIGReg
objective have different definitions even when both are written with the
letter $J$. For our own results, use the
[repository metric guide](../SIGReg/docs/METRICS.md).

## How these papers connect to this repository

The following is our interpretation of how the papers inform the project.

LeJEPA supplies the training objective we study. KerJEPA helps explain its
distribution comparison and separates the choice of objective from the
choice of estimator. VISReg suggests that the strength and structure of the
training signal also matter. Shared Gaussianization shows why agreement
about an ideal solution does not settle what a loss rewards elsewhere.

The failure modes should be distinguished:

| Work | Concern |
|---|---|
| VISReg | Near-collapse representations can receive too little corrective gradient. |
| Shared Gaussianization | Distribution matching can reward retaining variation that is **not shared** between views. |
| This repository | The alignment-plus-regularization trade-off can favor suppressing some information that **is shared** between views. |

Our experiments use synthetic Gaussian inputs and a trainable linear encoder
so that shared factors and representation geometry can be measured directly.
They do not establish the same behavior in the papers' image models. Also,
very small retained variance in an experiment is not by itself proof that
information is mathematically unrecoverable: the repository distinguishes
empirical near-collapse from its theorem about exact collapse.
See the [model guide](../SIGReg/docs/MODEL.md) and
[empirical report](../SIGReg/EMPIRICAL_REPORT.md) for those details.

When comparing claims across these papers, ask which of three things is being
studied: the ideal mathematical objective, its estimate from a finite batch,
or the behavior of the optimizer. A guarantee about one does not automatically
answer a question about the others.

For a first reading, follow the order used here: LeJEPA for the recipe,
KerJEPA for its mathematical interpretation, VISReg for training behavior,
and Shared Gaussianization for what the distributional guarantees do and
do not tell us about retained information.
