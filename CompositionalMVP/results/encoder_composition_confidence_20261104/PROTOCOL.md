# Confidence control comparison

Test whether preventing leaf confidence saturation improves the existing reuse
experiment. This amendment is fixed before new scientific training. Run the
same three renderers and three seeds, paired with the nine completed original
reuse runs. Use the same source files, initialization, augmentation streams,
batch schedules, optimizer, clipping, and 1000/3000/250 update budgets.

Center each seven-logit leaf vector and cap its Euclidean norm at 2 before
the original hard-state operation. Differentiate through that normalization.
The radius is fixed from the earlier diagnosis (initial centered norms were
approximately 1–2), without a parameter search. Centering and positive scaling
preserve hard choices. At fixed weights they also preserve ordinary and reuse
loss values and numerical inner table updates. Only their visual derivatives
change. The maximum softmax probability is bounded by about 0.591. Raw norms
and gradients are monitored because normalization can still weaken gradients
if raw scores grow. Compound tables retain their original gradient rule.

Apply the control from initialization through all training phases. Do not
resume from already collapsed models. Do not add losses, labels, interventions,
teacher features, capacity, or target adaptation. No early stopping or
target-based hyperparameter/checkpoint selection.

Before running, verify hard-code, ordinary/reuse loss and adapted-table
equivalence at the same weights; verify finite first and second derivatives,
reuse-only updates to every visual block, and zero updates when blocked.
Retain the original runtime gradient audits and frozen semantic grader. Check
normalization preserves hard choices on every training and grading CNN call.

Compare all nine pairs on source outcome fit, seven-value recovery using a
source-fitted leaf-only bijection, and the original common global semantic
mapping. The primary composition tests remain unseen compound meanings,
learned operation tables, donor-state transfer, necessity, and the complete
original pass criterion. Primitive recovery alone cannot count as composition.
Report every run and paired differences, including failures.

The primary question is the effect of confidence control under the existing
reuse objective. This comparison cannot establish that reuse is better than
ordinary prediction when both receive confidence control. A successful
comparison would establish an optimization rescue and its structural outcome,
not a new objective-benefit claim.
