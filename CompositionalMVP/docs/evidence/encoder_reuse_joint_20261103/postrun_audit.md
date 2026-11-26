# Independent completed campaign replay audit

The saved measurements pass independent replay and provenance verification. This is an audit of the results, not a claim that the research hypothesis succeeded.

All 45 source checkpoints use the fixed final 8,000-update schedule. Their warm-up units and source-only outcome calibration are verified.
Replayed 6,804 target records and 94,644 prediction arrays using independent NumPy scalar programs and baseline fits.
Maximum prediction difference: 1.1920929e-07. Maximum metric difference: 5.5249295e-08.

Target supports are nested at 32/128 rows and share the same disjoint 512-row query set. Source/checkpoint/prediction hashes match the main freeze manifest. No learner code or frozen input was modified.

Private grading was opened only after verifying the main freeze marker. Physical recovery, private renderer/outcome consistency, oracle predictions, and every scientific decision gate were recomputed independently.

Scientific full-positive result: **False**. The independent gates match the saved grader exactly.

| Scientific criterion | Pass |
|---|---|
| encoder_contrasts | False |
| encoder_accuracy | False |
| improves_warmup | True |
| physical_variables | True |
| dimension_discovery | True |
| actual_library_accuracy | False |
| same_run_conjunction | False |
| necessity | True |
| shortcut_margin | True |
| small_noise_robustness | True |
| positive_probe_valid | True |

Exact audit details and provenance are saved in `postrun_audit.json`. Script SHA-256: `c9435429e3aa8278d5981c9f5636267f54beb50ae8cd11b7a688f12e338e5fbb`.
