# Research goal and working principles

These instructions apply across the repository. They record the user's research
handoff and should guide the choice and interpretation of future work.

## North star

**Find a feasible, theoretically meaningful wedge into the question: What makes
a learned representation good?** Focus on self-supervised representation
learning, particularly JEPA/LeJEPA, and properties that are mathematically
well-defined, useful, and potentially enforceable through training objectives.

Disentanglement, compositionality, interaction structure, and accessibility of
information are candidate properties. Do not assume that compositionality is
the ultimate objective, that every good representation must disentangle its
variables, or that solving compositionality in full is necessary for success.

Favor conceptual insight and impact over elaborate machinery. A known technique
is appropriate if its application yields new understanding or guarantees.
Formalization is the main bottleneck; more broad desiderata or larger experiment
sweeps do not substitute for a concrete mathematical problem.

## Preferred setting and interpretation

- Prefer LeJEPA-style self-supervised learning from multiple augmented views,
  without requiring temporal prediction.
- Learn unknown primitives. Prefer no ground-truth factor labels, interventions,
  supplied primitive decomposition, or observed composition triples in training;
  prefer mask-free methods where feasible.
- Synthetic factors are acceptable for evaluation. Explicitly disclose any
  benchmark that supplies extra structure, supervision, or known cardinality.
- Prioritize properties of successfully optimized objectives, including
  population optima. Optimization failures and weak gradients are useful
  diagnostics but do not establish what an objective guarantees at its optimum.
- Prefer task-agnostic properties. For downstream generalization claims, specify
  the readout/function class, training support, and distribution shift.
- Keep information preservation, factor separation, interaction identification,
  and compositional generalization distinct. None automatically implies the next.
- Specify whether a property is invariant under reparameterization or depends on
  a coordinate system. Check coordinate changes, degenerate/redundant codes, and
  unconstrained readouts for shortcuts before recommending a regularizer.
- Beating an affine reconstruction bound establishes nonlinear predictive
  accessibility; it does not by itself establish compositionality. Likewise,
  factor recovery, reconstruction, and successful downstream probes alone do
  not prove reusable internal computation.

See [the repository overview](README.md) and
[the composition research overview](CompositionalMVP/README.md).
