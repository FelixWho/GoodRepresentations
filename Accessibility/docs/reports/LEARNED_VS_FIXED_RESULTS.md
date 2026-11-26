# Learned versus fixed features

Status: all three seeds completed successfully; generated reports and control outcomes inspected.

[Generated report](../../results/next_campaign_v1/LEARNED_VS_FIXED_RESULTS.md) is available. [Frozen protocol](../protocols/NEXT_CAMPAIGN_PROTOCOL.md), [submission record](../../results/next_campaign_v1/submission.json), [raw outputs](../../results/next_campaign_v1).

- oracle: `4663907`
- joint: `4663908`
- distortion: `4663909`
- reuse: `4663910`
- objectives: `4663911`
- report: `4663912`

No approximately20-seed expansion has been submitted. Review the smoke results first.

Smoke interpretation (exploratory, three seeds):

With oracle factors, the neural shared head achieves unseen MSE0.0107 versus0.1308 for fixed tanh products at128 training plus128 validation labels. With recovered JEPA codes, neural sharing gives0.8655 versus0.6864 for fixed tanh products. The full dictionary reaches0.0007 oracle error with16,384 noiseless labels, showing that the small-label disadvantage is not lack of expressivity. A larger oracle-only function-learning comparison is a possible separate question; the learned-JEPA benefit is not established.
