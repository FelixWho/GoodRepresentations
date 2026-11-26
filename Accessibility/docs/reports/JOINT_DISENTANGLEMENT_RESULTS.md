# Joint disentanglement

Status: all three seeds completed successfully; generated reports and control outcomes inspected.

[Generated report](../../results/next_campaign_v1/JOINT_DISENTANGLEMENT_RESULTS.md) is available. [Frozen protocol](../protocols/NEXT_CAMPAIGN_PROTOCOL.md), [submission record](../../results/next_campaign_v1/submission.json), [raw outputs](../../results/next_campaign_v1).

- oracle: `4663907`
- joint: `4663908`
- distortion: `4663909`
- reuse: `4663910`
- objectives: `4663911`
- report: `4663912`

No approximately20-seed expansion has been submitted. Review the smoke results first.

Smoke interpretation (exploratory, three seeds):

The joint extensions do not establish an advantage over their corresponding post-hoc recovery methods. Higher-order joint fine-tuning has mean unseen-pair MSE0.426 versus0.329 for post-hoc recovery with the endpoint-moment head. Its independent signal-floor checks pass in all three seeds, so this negative result is not a failed annihilation guard. Paired intervals remain wide. Do not expand the joint campaign yet.
