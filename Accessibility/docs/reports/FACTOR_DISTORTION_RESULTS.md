# Factor distortion

Status: all three seeds completed successfully; generated reports and control outcomes inspected.

[Generated report](../../results/next_campaign_v1/FACTOR_DISTORTION_RESULTS.md) is available. [Frozen protocol](../protocols/NEXT_CAMPAIGN_PROTOCOL.md), [submission record](../../results/next_campaign_v1/submission.json), [raw outputs](../../results/next_campaign_v1).

- oracle: `4663907`
- joint: `4663908`
- distortion: `4663909`
- reuse: `4663910`
- objectives: `4663911`
- report: `4663912`

No approximately20-seed expansion has been submitted. Review the smoke results first.

Smoke interpretation (exploratory, three seeds):

Interaction accessibility depends on distortion type, not just information preservation. At the declared strongest distortion, endpoint-head unseen MSE is0.813 for invertible nonlinear mixing,0.075 for an invertible coordinatewise warp, and0.894 for noise. These strength settings are not matched for primitive error. Automatic recovery also worsens the exact-factor control on average; examine that finite-sample instability before expanding the recovery sweep.
