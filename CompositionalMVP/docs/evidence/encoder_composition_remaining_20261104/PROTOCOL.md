# Remaining primitive recovery diagnosis

This protocol is fixed before new scientific runs. All losses remain the
original equally weighted ordinary and reuse objective with four inner table
updates. Outcomes, not primitive meanings, are the training labels. No target
data selects models, budgets, or parameters. There are three renderer seeds
and three initialization seeds in every condition.

1. Longer training: fork each confidence-controlled step-4000 checkpoint before
   final source fitting. Preserve weights, Adam state and data RNG. Continue
   for 3000 additional reuse updates, then perform the same final 250 ordinary
   updates. Total budget is 7250, compared with 4250; reuse updates double from
   3000 to 6000. Compare against the corresponding completed confidence run.
   The continuation changes only budget, not learning rate or objective.
2. Matched image structure controls: discover the seven distinct canonical
   glyph patches by equality in public source images, with pixel-derived spans.
   A nearest-prototype image reader handles the bounded image noise. A learned
   seven-by-seven assignment maps these anonymous patch classes to the seven
   existing state IDs. It receives gradients from the same outcome/reuse loss.
   The free control can merge classes; the bijective control chooses a maximum
   weight one-to-one assignment, making merges impossible. Both use the same
   initialized scores, source data, optimizer, tables, bounded straight-through
   estimator and original 4250-update budget. No primitive semantics are given.
   Fixed root label naming is retained; the code permutation is learned, not
   oracle-aligned. All compound computations remain learned encoder tables.
3. Gradient diagnostic: on frozen confidence-controlled models and fixed
   unaugmented source episodes, enumerate all 42 single-prototype code changes.
   Compare their actual ordinary-plus-reuse loss changes, including the actual
   inner table updates, with the finite-direction prediction from the current
   surrogate gradient. This tests agreement of the surrogate with useful
   discrete moves, not equality to a nonexistent smooth derivative of argmax.
   These diagnostic changes never enter deployed models or target evaluation.

The structure controls deliberately supply a strong prior: distinct source
glyphs must remain distinct. They are not the COMPOSITION paper's layer-fusion
architecture, not a general variable-discovery method, and not a guarantee of
composition. The free prototype control is essential to separate the effect
of simpler perception from the nonmerging constraint. Primitive recovery is
assessed separately from the original compound, table, donor and necessity
tests. The original numerical objective is reused; architecture and gradient
surrogate changes in the two matched controls are documented explicitly.

The linked paper is read as evidence about architectural inductive bias, not
as proof that an encoder-only objective or variable recovery theorem follows.
Conclusions about needing a new objective require distinguishing a good-loss
bad-representation solution from persistent high-loss optimization failures.
