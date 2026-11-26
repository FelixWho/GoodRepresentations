# Self-supervised reuse

Status: all three seeds completed successfully; generated reports and control outcomes inspected.

[Generated report](../../results/next_campaign_v1/SELF_SUPERVISED_REUSE_RESULTS.md) is available. [Frozen protocol](../protocols/NEXT_CAMPAIGN_PROTOCOL.md), [submission record](../../results/next_campaign_v1/submission.json), [raw outputs](../../results/next_campaign_v1).

- oracle: `4663907`
- joint: `4663908`
- distortion: `4663909`
- reuse: `4663910`
- objectives: `4663911`
- report: `4663912`

No approximately20-seed expansion has been submitted. Review the smoke results first.

Smoke interpretation (exploratory, three seeds):

The original-observation oracle control succeeds: endpoint-head unseen MSE0.0096. The same head gives0.785 for JEPA plus higher-order recovery and0.305 for ICA plus the same recovery; ICA without recovery gives0.254. These are three-seed means with wide intervals. This smoke run does not demonstrate a JEPA-specific advantage. Diagnose factor extraction against ICA before another large encoder campaign.
