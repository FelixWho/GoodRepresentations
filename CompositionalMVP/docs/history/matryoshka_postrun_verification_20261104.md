# Independent postrun verification

Status: **incomplete**. Independently verified evaluations: 0/180.
Budget-complete training records with matching file digests: 1. Checkpoint payloads and training logs independently verified: 1. Partial checkpoints present: 0.

This verifier reads saved artifacts only. It does not construct or run an encoder, fit probes, update weights, or use the GPU. A successful audit establishes that the published results match the frozen evidence; it does not by itself establish learned compositionality.

Manifest SHA256: `7716a086b1ddb4dae2ae7aacad3410cbd66c94c1dd0b32673029c4bf94a07828`.
Verifier SHA256: `ad83ad60c0b250e063ccd48a10a94524a316a26a8289935049fe74ec05ddffcb`.

| Family | Condition | Verified runs | Composition passes | Final logged saturation, median | Final logged effective rank, median |
|---|---|---:|---:|---:|---:|
| additive_image | additive | 0/5 | 0 | N/A | N/A |
| additive_image | direct | 0/5 | N/A | N/A | N/A |
| additive_image | full | 0/5 | 0 | N/A | N/A |
| additive_image | full_compute | 0/5 | 0 | N/A | N/A |
| additive_image | nested | 0/5 | 0 | N/A | N/A |
| additive_image | one_child | 0/5 | 0 | N/A | N/A |
| additive_image | random | 0/5 | 0 | N/A | N/A |
| additive_image | untied_params | 0/5 | 0 | N/A | N/A |
| additive_image | untied_width | 0/5 | 0 | N/A | N/A |
| mixed_image | additive | 0/5 | 0 | N/A | N/A |
| mixed_image | direct | 0/5 | N/A | N/A | N/A |
| mixed_image | full | 0/5 | 0 | N/A | N/A |
| mixed_image | full_compute | 0/5 | 0 | N/A | N/A |
| mixed_image | nested | 0/5 | 0 | 0.99966 | 8.2775 |
| mixed_image | one_child | 0/5 | 0 | N/A | N/A |
| mixed_image | random | 0/5 | 0 | N/A | N/A |
| mixed_image | untied_params | 0/5 | 0 | N/A | N/A |
| mixed_image | untied_width | 0/5 | 0 | N/A | N/A |
| nonlinear_vector | additive | 0/5 | 0 | N/A | N/A |
| nonlinear_vector | direct | 0/5 | N/A | N/A | N/A |
| nonlinear_vector | full | 0/5 | 0 | N/A | N/A |
| nonlinear_vector | full_compute | 0/5 | 0 | N/A | N/A |
| nonlinear_vector | nested | 0/5 | 0 | N/A | N/A |
| nonlinear_vector | one_child | 0/5 | 0 | N/A | N/A |
| nonlinear_vector | random | 0/5 | 0 | N/A | N/A |
| nonlinear_vector | untied_params | 0/5 | 0 | N/A | N/A |
| nonlinear_vector | untied_width | 0/5 | 0 | N/A | N/A |
| objects_image | additive | 0/5 | 0 | N/A | N/A |
| objects_image | direct | 0/5 | N/A | N/A | N/A |
| objects_image | full | 0/5 | 0 | N/A | N/A |
| objects_image | full_compute | 0/5 | 0 | N/A | N/A |
| objects_image | nested | 0/5 | 0 | N/A | N/A |
| objects_image | one_child | 0/5 | 0 | N/A | N/A |
| objects_image | random | 0/5 | 0 | N/A | N/A |
| objects_image | untied_params | 0/5 | 0 | N/A | N/A |
| objects_image | untied_width | 0/5 | 0 | N/A | N/A |

Saturation, effective rank, variance and gradient activity are descriptive diagnostics with no new success thresholds. The JSON retains their time series and counts positive/zero encoder gradients. Structural constraints and the original 408 composition gates are checked separately. Full-compute continuations inherit the parent's periodic diagnostics; their short extra training interval may have no new 2,500-step diagnostic. Their final parameter bounds and optimizer budget are checked directly from the final checkpoint.

## Independently recomputed comparisons

No comparison has five independently verified paired seeds yet.

A family-level composition claim requires at least four of five verified seed passes. A comparison advantage without those passes does not establish composition.

## Evidence status

No inconsistency found in the evidence checked.
The campaign is not certified complete. Pending, partial, unevaluated, invalid or inventory-only records are not completed scientific evidence.
Published report verified: True.
