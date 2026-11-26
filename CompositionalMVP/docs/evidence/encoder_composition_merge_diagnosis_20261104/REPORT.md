# Why the composition encoder merges primitive values

The evidence identifies a failure to optimize the hard categorical encoder.
Merging values creates unavoidable outcome errors; it does not provide a
competitive low-loss solution. The training rule nevertheless allows the
encoder to become very confident in an incomplete set of distinctions and
almost eliminate the signal that could change those decisions.

These checks use the 27 completed models, source images and outcomes, and exact
replays of the original nine warmups. The primary experiment and its accepted
code are unchanged. No target files are read, no extra training epochs are
added, and no new objective or experimental condition is proposed.

## Merging values cannot solve the source objective

In every renderer, an already-observed three-leaf source layout contains seven
images with the same first two primitive patches and seven different third
patches. All seven observed outcomes differ. Consequently, every pair of the
seven anonymous patch classes must remain distinguishable to predict these
source images perfectly. This test uses raw patch equality and public outcomes;
it does not require knowing the private arithmetic or primitive meanings.

For each frozen model, a second calculation groups all source images by layout
and their complete tuple of primitive codes. It then permits an arbitrarily
powerful decoder to choose the best outcome distribution for each group. This
is more information and capacity than the actual root readout receives. When
one group contains different correct outcomes, its best cross-entropy remains
positive. Class weighting and equal layout weighting match the source loss.

| Source diagnostic | Median across nine reuse runs |
|---|---:|
| Actual ordinary source cross-entropy | 1.803 nats |
| Lowest possible cross-entropy with the frozen primitive distinctions, even with an unrestricted decoder | 1.279 nats |
| Highest possible balanced accuracy with those distinctions and unrestricted decoding | 40.8% |

These entropy bounds refer to the complete unaugmented source corpus. Across
277,056 freshly augmented source leaf observations in the fixed diagnostic
episodes, all 27 models retain exactly their corresponding unaugmented codes.
This sampled agreement does not enumerate every possible augmentation.

As a separate capacity check, analytically assigned weights in the exact
accepted CNN and two-table architecture distinguish all seven glyphs and apply
the true operations. They achieve essentially 100% source accuracy and ordinary
cross-entropy about 0.000037 nats. Both terms of the actual differentiated reuse
objective are also below 0.0001 on eight fixed noisy source episodes per world.
This uses private semantics to construct a witness; it is not a learned result
or evidence that the optimizer discovers that solution. The pixel separation
is robust to the prescribed bounded noise.

The candidate objective is the equally weighted sum of ordinary source loss
and post-adaptation query loss. Both terms are nonnegative. Its ordinary term
penalizes the errors caused by merging, and correct representations and tables
can make both terms approach zero. Merging these values therefore cannot be a
zero-loss global solution. This conclusion does not prove that every good
solution has the desired reusable compound semantics.

## The incomplete distinctions become confident during warmup

The original 1,000 ordinary source updates were replayed for every renderer and
initialization. All 90 logged warmup loss and gradient-norm values match
exactly. The full active and blocked gradient/update audit at the first reuse
episode also matches exactly for all nine models, providing a numerical check
of the previously unsaved end-of-warmup states.

At initialization, the hard classifier uses only two or three codes for seven
patch classes. By the end of warmup it uses two to five codes. Its median peak
softmax value is already 0.99993 while source outcome accuracy is only 20.4%.
These softmax values describe the backward approximation, not correctness.

| Renderer | Initialization | Initial codes used | Codes after warmup | Exact primitive assignments unchanged from warmup to final reuse model |
|---|---:|---:|---:|---|
| 0 | 17 | 3 | 4 | Yes |
| 0 | 29 | 2 | 3 | Yes |
| 0 | 43 | 2 | 3 | Yes |
| 1 | 17 | 2 | 5 | Yes |
| 1 | 29 | 2 | 2 | Yes |
| 1 | 43 | 2 | 4 | Yes |
| 2 | 17 | 2 | 4 | Yes |
| 2 | 29 | 3 | 3 | No |
| 2 | 43 | 3 | 4 | Yes |

Thus the failure is present before reuse training starts. In eight of nine
reuse runs, the primitive assignments remain exactly unchanged through all
3,000 reuse updates and 250 final source updates. The remaining model changes
its assignments while still using three codes. Extra reuse training at the
original budget did not resolve the collisions.

## Confidence changes the training signal without changing the loss

The forward classifier chooses the largest logit and sends an exact one-hot
code. Its backward rule substitutes a softmax derivative. For logits \(\ell\)
and any positive scale \(c\),

\[
\operatorname{argmax}(c\ell)=\operatorname{argmax}(\ell).
\]

But with \(p_c=\operatorname{softmax}(c\ell)\), the substituted derivative
with respect to the original logits is

\[
c\left(\operatorname{diag}(p_c)-p_c p_c^\top\right).
\]

For a unique winning logit this derivative approaches zero as confidence grows.
The forward loss does not distinguish those scales. The substituted gradient
is not the true derivative of the hard discrete decisions.

The controlled test rescales only leaf logits in temporary graphs, using eight
fixed source episodes for every frozen model. All hard leaf codes, adapted
table values, ordinary losses, reuse losses, and table gradients remain
bit-for-bit identical. Across nine reuse models and their 72 episodes, the
reuse gradient reaching the original visual logits changes as follows. The
chain-rule factor from the scale operation is included.

| Leaf logit scale | Median gradient norm relative to the original scale |
|---|---:|
| 0.5 | 1,544 times larger |
| 0.25 | 52,326 times larger |
| 0.1 | 123,260 times larger |
| 1 | Unchanged |
| 2 | 0.00000025 times as large |
| 4 | Zero at the median in float32 |

This directly establishes a confidence-dependent suppression of the training
signal at the failed checkpoints. The earlier implementation audit established
that reuse gradients reach and update the encoder. Nonzero updates did not
ensure that the hard assignments would improve.

## What the checks establish

The observed value collisions are an optimization failure under this hard
forward and soft backward training rule. They are already present after
ordinary warmup, impose a substantial prediction penalty, and persist while
the confidence scale suppresses corrective gradients. The objective has no
incentive to reduce its value by merging these distinguishable primitives;
the training procedure can still become stuck with those merges.

The scale intervention establishes the suppression mechanism, not that
saturation is the only cause. Weak initial credit assignment through random
tables, hard intermediate decisions, and coordination between perception and
tables may also matter. No controlled retraining intervention isolates their
relative contributions or demonstrates a successful rescue. These checks do
not establish that unlimited additional training would fail, or that the reuse
objective would demonstrate composition once optimization succeeds.

[Frozen source diagnostics](../../../results/encoder_composition_merge_diagnosis_20261104/frozen_diagnosis.json) ·
[Exact warmup replays](../../../results/encoder_composition_merge_diagnosis_20261104/warmup_replay.json) ·
[Verification and source hashes](../../../results/encoder_composition_merge_diagnosis_20261104/verification.json)
