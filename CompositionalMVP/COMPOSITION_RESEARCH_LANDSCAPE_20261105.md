# Research landscape: discovering reusable composition

Search date: November 5, 2026. Literature review only; no experiments or changes to the training proposal. The cancelled jobs remain stopped.

## Question and evidence standard

The target is an encoder that discovers reusable computations from complete observations, without supplied semantic variables, their true count, controlled interventions, or a masking procedure assumed to hide relevant information. The interesting outcome is an intermediate result that existing learned operations can use in unfamiliar combinations. Recovering factors, generating a novel combination through a decoder, and reusing a computation are different achievements.

This is a targeted landscape review, not an exhaustive systematic review. Primary papers and author project pages support the entries below. Methods were inspected for the closest matches, especially Schug et al., SEM-IL, SysBinder, COMET, Abstractors, Slot Abstractors and the object-centric consistency result. Some broader leads were screened through primary abstracts or author summaries. A 2025 predictive-learning preprint was located but its full text was inaccessible; it is not used as evidence here.

I did not find a demonstrated method satisfying the entire target simultaneously. That is a search finding, not a proof that the problem is impossible. The strongest leads impose different kinds of structure or obtain additional information through task variation, temporal observations, or domain assumptions.

## Closest leads and what they actually establish

### 1. Hidden computational modules across tasks

**Schug et al., Discovering modular solutions that generalize compositionally, ICLR 2024.** A task embedding selects combinations of shared network parameters through a hypernetwork. The learner observes task demonstrations, not the true module assignments. Under a specified teacher–student model, identification is possible up to a linear transformation when task support covers modules and connects overlapping combinations; capacity restrictions also matter. Finite-data meta-learning experiments test unfamiliar task combinations. This concerns computational modules, but assumes grouped input–output demonstrations and a particular family of compositions, rather than learning from unlabelled individual images. [Paper, methods and theory](https://arxiv.org/html/2312.15001v2).

**Inspiration, not an established extension:** require the same learned computation to explain multiple contexts with overlapping demands. The unresolved part is obtaining those demands from unlabelled observations without supplying the decomposition.

### 2. Relearning as indirect pressure

**Ren et al., Improving Compositional Generalization Using Iterated Learning and Simplicial Embeddings, NeurIPS 2023.** Training alternates imitation of the previous encoder's sampled categorical representations with ordinary task learning; the trained student becomes the next teacher. The experiments include controlled vision and molecular prediction. The interaction phase uses target labels, and the demonstrated endpoints concern representation structure and task generalization. It is not a verified objective for nested encoder computations from unlabelled images. [Method, Section 3.3](https://arxiv.org/html/2310.18777v1).

**Jarvis et al., Compositionality and systematicity emerge from iterated learning in deep linear networks, PNAS 2026.** Exact learning-dynamics analysis shows how multiple generations can reveal compositional output structure beyond a single optimally early-stopped learner. The authors distinguish that result from systematic handling of inputs, which can require very large datasets. This is a tractable linear-network theory, not an arbitrary-image guarantee. [Author summary and publication](https://www.raillab.org/publication/jarvis-2026-compositionality/).

**Inspiration:** a representation may be selected for how readily a fresh learner acquires and reuses it, as well as its immediate reconstruction quality. A self-supervised application remains an untested extension; collapse and loss of useful detail would need explicit controls.

### 3. Relations as a restricted information channel

**Altabaa et al., Abstractors and relational cross-attention, ICLR 2024.** One attention branch computes comparisons between inputs but transmits reference vectors as values, separating relational processing from ordinary content processing. It improves relational-task sample efficiency. The experiments use task supervision, and restricting the branch does not prove that an upstream encoder cannot encode unwanted information into comparisons. [Architecture, Section 2](https://arxiv.org/html/2304.00195v4).

**Mondal et al., Slot Abstractors, 2024.** Slot Attention extracts objects without segmentation labels; Abstractor layers then reason about their relationships. Crucially, Section 4.3 pretrains the image encoder on reconstruction, freezes it, and trains the reasoning component using task labels. Its success cannot demonstrate that a composition objective trains the image encoder. [Experimental protocol](https://arxiv.org/html/2403.03458v1).

**Inspiration:** constrain what an operation can read, not only its size. A relation-oriented channel is a different bias from a generic information bottleneck, but the unsupervised learning signal and upstream shortcuts remain unresolved.

### 4. Discovering compatible parts from images

**Singh et al., Neural Systematic Binder (SysBinder), ICLR 2023.** The encoder alternates competition for image features with independent updates of blocks inside object slots. Blocks retrieve soft combinations from learned prototype memories. Reconstruction trains the model without factor labels; experiments demonstrate factor recovery and generation after swapping blocks. Slot, block and prototype counts are capacity choices. The prototype selection is soft, so it is not a hard finite-bit channel. Its principal achievement is recombinable attributes, not learned nested computations between them. [Method and ablations](https://arxiv.org/html/2211.01177v2).

**Baek et al., Dreamweaver, 2025.** Extends block-slot representations to video, using independent recurrent updates, learned attractor memories and multiple-future-frame prediction. It reports static/dynamic factor separation and videos generated from recombined concepts. This adds temporal information and prediction targets; it is outside the current single-image experiment. Its recombination evidence also differs from actual-consumer tests of encoder computations. [Paper](https://arxiv.org/html/2501.14174v1).

**Inspiration:** shared prototype memories and competition could help observations produce compatible constituent representations. They do not themselves supply a reason to learn a reusable binary operation.

### 5. Concepts represented by constraints

**Du et al., Unsupervised Learning of Compositional Energy Concepts (COMET), NeurIPS 2021.** An image encoder produces components that condition a shared energy function. Reconstruction minimizes the sum of these functions over an image, approximated through gradient steps. The model is trained without semantic labels and demonstrates recombination of global and local concepts, including across independently trained models. The number of inferred components is configured. This is composition through joint constraint satisfaction in generation, rather than evidence of hierarchical composition inside the encoder. [Method](https://arxiv.org/html/2111.03042v1).

**Inspiration:** a reusable concept can specify which states are compatible with it, rather than storing an answer vector. Combining constraints provides a concrete meaning for composition. Extending this idea to learned relations among latent states would be new work; COMET does not establish that extension.

### 6. Consistency between discovered objects and recombinations

**Brady et al., Provably Learning Object-Centric Representations, ICML 2023.** Establishes object identification under compositionality and irreducibility assumptions on the rendering process. Its compositionality assumption limits which object can influence an output coordinate. This is a structural identifiability result, not discovery of general mechanisms between variables. [Paper](https://proceedings.mlr.press/v202/brady23a.html).

**Wiedemer et al., Provable Compositional Generalization for Object-Centric Learning, ICLR 2024.** An additive decoder can generalize to recombined slots while the encoder still fails on the resulting images. A decode–reencode consistency loss addresses that mismatch under the paper's assumptions, including appropriate training support. The target remains recovery of object slots on new combinations. The guarantee cannot be transferred to unrestricted nonlinear mechanism composition or arbitrary self-generated cycles. [Author explanation and paper](https://brendel-group.github.io/objects-compositional-generalization/).

**Inspiration:** distinguish a compositional generator from an encoder that recognizes compositions. Our previous decoder-only successes are exactly the sort of distinction this literature makes necessary.

## Adjacent mechanisms with stronger assumptions

| Work | Useful mechanism | Why it is not the current solution |
|---|---|---|
| [Neural Production Systems, NeurIPS 2021](https://arxiv.org/abs/2103.01937) | Shared rules bind to entities and sparsely update their states. | Visual dynamics prediction and entity-oriented structure; not an objective for individual unlabelled images. |
| [Homomorphism AutoEncoder, ICML 2023](https://proceedings.mlr.press/v202/keurti23a.html) | Learns representations and action operators whose compositions agree with observed transformations, without knowing the transformation group beforehand. | Requires actions and associated transitions. Learning group composition does not by itself establish general composition among latent variables. |
| [Mechanism sparsity regularization, CLeaR 2022](https://proceedings.mlr.press/v177/lachapelle22a.html) | Jointly learns latent factors and sparse dependencies. | Theory uses temporal/auxiliary variation and graph conditions; the primary identification target is disentanglement, not portable intermediate computations. |
| [Stacked Capsule Autoencoders, NeurIPS 2019](https://arxiv.org/abs/1906.06818) | Learns parts and objects using geometric relationships and reconstruction. | Strong geometric part–whole assumptions. Useful evidence that architectural constraints can organize unsupervised learning, but not a general mechanism learner. |
| [Flexible multitask computation in recurrent networks utilizes shared dynamical motifs, 2024](https://www.nature.com/articles/s41593-024-01668-6) | Reports reusable internal dynamical computations across related tasks and transfer. | Structured task inputs and supervised task demands supply information absent from an unlabelled image collection. This entry was screened through the primary abstract/indexed paper text; direct full-text access was unavailable. |
| [Human-like systematic generalization through a meta-learning neural network, Nature 2023](https://www.nature.com/articles/s41586-023-06668-3) | Learns systematic behavior through episodes requiring unfamiliar combinations. | Task episodes are constructed using latent grammars; this is training on compositional demands, not discovering those demands from raw images. |

## Findings that should prevent another premature proposal

**Modules do not automatically specialize.** Mittal, Bengio and Lajoie compare learned modular systems with their available potential on known modular data. Their results expose routing and specialization failures even in controlled settings. A bank of reusable functions alone is insufficient evidence. [Is a Modular Architecture Enough?, NeurIPS 2022](https://arxiv.org/html/2206.02713v1).

**Information access matters.** Jarvis et al. analyze linear modules and show how noncompositional input/output structure can interfere with specialization. Their positive result requires suitable partitioning; learning that partition is not solved by the result. Do not universalize this linear analysis, but it directly motivates investigating module inputs. [On the Specialization of Neural Modules, ICLR 2023](https://arxiv.org/html/2409.14981v1).

**Discovering what a module should read is a separate learning problem.** Boopathy et al. initialize module projections using a kernel-based criterion, then train on task loss. The study assumes additive modular targets and uses kernels tailored to the considered problems. It is an optimization/structure lead, not an unsupervised composition theorem. [Breaking Neural Network Scaling Laws with Modularity, ICLR 2025](https://arxiv.org/html/2409.05780v2).

**Disentangled features do not settle generalization.** Lippl and Stachenfeld derive limits and shortcut failures for kernel learners with fixed compositionally structured representations. Their restricted setting supports taking representation geometry, task structure and feature learning seriously; it does not prove all nonlinear learners share those limits. [When does compositional structure yield compositional generalization?](https://arxiv.org/html/2405.16391v2).

**The Bengio-linked theory supplies hypotheses, not an implemented universal solution.** Appendix F discusses direct regularization and shared structure across tasks. Its multi-task argument is especially relevant: a library may become economical across many related tasks even when it adds complexity for one task. This is a motivation to investigate, not a proof that our reconstruction-plus-bits objective produces reusable computations. [A Complexity-Based Theory of Compositionality, version 3](https://arxiv.org/html/2410.14817v3).

## Updated research priorities

These are judgments drawn from the landscape, not reported results or approved experiment plans.

1. **Understand module discovery across overlapping demands.** Schug et al. is the most direct lead for discovering reusable computation. The research gap is how to obtain useful demands and context variation without secretly supplying tasks, semantic variables or interventions.
2. **Study learning dynamics as an alternative source of pressure.** Iterated learning is a concrete protocol with empirical and theoretical backing in narrower settings. Its unsupervised extension must be tested against ordinary distillation, information loss and factorization without computation.
3. **Separate discovery of constituents from discovery of operators without freezing away their interaction.** SysBinder provides an image-based discovery reference; Abstractors provides an information-access bias. Their combination is not an established solution, and the frozen-encoder Slot Abstractor protocol would not answer our target question.
4. **Consider constraint composition as a distinct hypothesis.** COMET makes composition operational through simultaneous satisfaction of learned functions. It deserves examination before committing to discrete program search, while keeping the encoder-versus-generator distinction explicit.

The common unresolved issue is an observational signal that makes reusing a computation advantageous over reading, storing or jointly encoding the desired answer. No generic compression, independence, sparsity or consistency term in this review can be treated as automatically providing that signal. The literature gives concrete narrower mechanisms and failure cases with which to refine the question.
