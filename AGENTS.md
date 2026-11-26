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

The desired contribution is a small but consequential piece of theory:

1. A precise, testable hypothesis about representation quality.
2. A theorem or counterexample explaining when the property emerges, fails,
   or matters.
3. A practical consequence: a regularizer, a useful application of an existing
   method, or a better evaluation criterion.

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

## How to choose the next research question

For each candidate, state: (1) what is observed, learned, and assumed;
(2) a mathematical definition of the desired property; (3) a failure case for
existing objectives; (4) an assumption or constraint supporting a positive
result; and (5) an experiment that distinguishes the hypothesis from alternatives.

Start with the smallest nontrivial setting, perhaps two or three latent variables.
Prefer a theorem, counterexample, and minimal numerical experiment before a
large campaign. Select one precise question rather than pursuing every direction.

The user's preferred directions, in order, are:

1. **Objective guarantees (Direction B):** define a restricted notion of
   composition or simple-readout accessibility; study what LeJEPA guarantees at
   the population optimum. Seek equally optimal representations with different
   behavior and the weakest useful constraint that distinguishes them. Go beyond
   the standard observation that invertible transforms preserve information.
2. **Factor recovery and generalization (Direction A):** relate approximate
   disentanglement to quantitative guarantees on unseen combinations, with an
   explicit downstream class and a nontrivial connection to JEPA. The elementary
   row-span criterion for unrestricted linear coefficients on polynomial features
   is a starting point, not a novelty claim; consider support and conditioning.
3. **Interaction identification (Direction C):** investigate reconstruction-free
   recovery of interaction structure beyond DSReg, while checking existing
   higher-order identifiability work. A mixed-derivative interaction graph is
   relative to the latent coordinates and observation map; it is not a set of
   reusable composition rules.

Restricted interaction features and frozen-teacher reconstruction (Direction D)
remain tools for studying accessibility. Require bounded feature complexity,
appropriate held-out-combination tests, and checks against reparameterization
shortcuts.

## Code quality

Keep experiment code minimal and readable. Reuse existing training and evaluation
functions, remove duplicated logic and unused output, and avoid new frameworks or
configuration layers for one-off experiments. Prefer straightforward functions and
one statement per line; do not trade readability for a smaller line count. Keep
checks that protect the scientific validity and reproducibility of the experiment.

Put new protocols and reports in the strand's `docs/` directory, linked from its
index. Keep raw outputs in ignored `results/` directories and exports out of Git.
Preserve frozen run snapshots and hash-locked historical proposals during cleanup.

## Slurm resource requests

Use realistic, stage-specific wall-time limits for future jobs. Estimate them
from comparable completed runs and allow a modest buffer for runtime variation
and startup overhead. Avoid blanket multi-hour limits for jobs that take minutes;
shorter accurate requests can improve backfill opportunities. Reassess the limits
when the workload, data size, hardware, or training budget changes.

## Prior work and historical experiments

Before claiming novelty, check LeJEPA/SIGReg, DSReg, VISReg, PEIRA, lambda-JEPA,
Sphere-JEPA, additive decoders (Lachapelle et al.), interaction asymmetry
(Brady et al.), Uselis et al. and formal theories of representational
compositionality, Causal-JEPA, JEPA-Anything, and BRo-JEPA. These are leads from
the handoff, not verified bibliographic entries or established claims. Verify
the actual papers, assumptions, and overlap. Do not claim composition in JEPA
is unexplored or rebrand an existing result as novel merely by using JEPA terms.

The user-supplied [BroJEPA PDF](papers/BroJEPA.pdf) is an inspiration resource,
not independently validated evidence. Check its assumptions, proofs, experiments,
and cited sources before relying on its claims or using them as research premises.

Treat existing proposals, approvals, reports, and benchmarks as historical
evidence, not as a replacement for this north star or an instruction to launch
the next campaign. Preserve distinctions between proposed, implemented, tested,
failed, and cancelled work. This guidance does not resume cancelled jobs.

See [the repository overview](README.md) and
[the composition research overview](CompositionalMVP/README.md).
