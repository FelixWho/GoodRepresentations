# Second independent review of the encoder reuse proposal

Verdict: **NEEDS REVISION** for one remaining interpretation blocker.

Reviewed the v2 proposal identified by SHA256
`d26d5916908015126068a620cc410afdcb1eb36300aabfdf4a6213a77e67d081`.
No experiments, tests, training, numerical sweeps, or learner code were run.

## Resolution of the first review

All six first-review blockers are substantively resolved:

1. Primary encoders and their actual libraries use fixed-final checkpoints;
   validation selection is restricted to the same fresh readout for all arms.
2. Private task bindings, renderer rules, split counts, source episodes,
   global outcome units, seeds, and route/update rules are specified.
3. Target query labels must not affect learning or routing; source query
   labels must change the encoder's reuse gradient on a fixed-route fixture.
4. Forward clipping is removed. Actual-code affine and spline baselines,
   module-removal margins, body-identity checks, and physical naming criteria
   now have operational definitions.
5. A separate true-factor positive diagnostic checks the bounded probe's
   ability on ideal inputs. Source-fit and gradient-pressure flags are defined
   without pretending to establish global convergence or automatically
   extending training.
6. Training outputs, standardized coordinates, whitened mixtures, and DSReg
   coordinates have distinct definitions, heads, calibration sets, and claims.

The differentiable support-fit quadratic ridge control is defensible. It
receives the same support/query labels and is capable of expressing all
source targets on ideal factors. It intentionally has a more flexible
adaptation rule and different support-feature derivatives than the discrete
reuse model; the independent-mechanism arm supplies the closer structural
sharing comparison. The supported claim concerns this specified training
procedure, not an architecture-independent property of a scalar regularizer.

The common warm-up reference also prevents calling lesser deterioration an
absolute improvement. DSReg remains a post-training operation in every arm,
so it cannot detach the source loss from the encoder. The proposal correctly
does not assert its identifiability theorem still applies automatically.

## Remaining blocker

**The shuffled-source diagnostic must distinguish its encoder from its
original library.** The failure table currently says that it “must fail
cubic/factor-and-transfer conjunction.” That wording can incorrectly reject
a sound result from the common fresh-head assay.

A shuffled-source encoder still receives the base image objective. DSReg may
expose its factors, and a fresh library subsequently trained on clean source
outcomes may legitimately predict cubic targets well. This is not source-label
leakage and should not be required to fail.

State that the frozen library actually trained on shuffled outcomes is the
negative control for learning mechanisms from meaningful source outcomes.
Its cubic/necessity results are evaluated without clean refitting. Evaluate
the shuffled encoder through the common clean readout normally; its result
is an additional control for whether meaningful shared-task gradients helped
representation learning. Unexpected success of the original shuffled library
should trigger an audit and qualify attribution, rather than automatically
proving leakage. Specify whether the same practical improvement margins are
required versus the shuffled encoder or whether it is descriptive.

## Nonblocking clarification recommended

Add a short analytical fixture for the earlier one-factor shortcut. A code
\((s,s^2,s^4)\) contains multiple coordinates and supports cross-products while
depending on only one underlying variable. It therefore cannot establish
multi-variable composition just by executing two calls. In the proposed
independent-factor worlds, if \(s=a\) and the code retains only functions of
\(a\), it cannot recover the other factors or predict \(abc\), since
\(\mathbb E[abc\mid a]=0\). This explains why independent factors, held-out
factor recovery, and actual-code shortcut probes matter. It requires no new
run and supplies no variables to the learner.

## Conditional approval scope

After resolving the shuffled-control distinction, I see no remaining blocking
issue in the design. A positive result would support that, under the named
synthetic image family, capacity, initialization, loss weight, and optimization
budget, shared-mechanism training improves the encoder's utility for new
nonlinear compositions relative to the stated controls, while its actual
frozen library demonstrates functional reuse. It would not establish a
universal objective, natural-image success, or unconditional identifiability.
