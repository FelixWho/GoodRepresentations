# Implementation details fixed before the encoder reuse experiments

The approved proposal remains unchanged. This note fixes operational details
before training or inspecting any new model result. The independent code
review checks these details as well as the approved proposal.

- Primary encoders and actual source libraries use the final 8,000-source-update
  checkpoint. Fresh readouts select by mean task source-validation NMSE using
  the same fixed validation episode and rule in every arm and basis.
- Source mechanism initialization uses seed \(20000+s\), a distinct stream
  from fresh-readout seed \(80000+s\). Source arms start with identical
  mechanism weights; independent arms receive separate copies. All encoder
  optimizers reset identically after the common image-only warm-up.
- To implement the proposal's same-run requirement conservatively, each dataset
  must have at least two of its three identical seeds simultaneously satisfy
  common-readout cubic NMSE \(\leq0.05\), actual-library cubic NMSE
  \(\leq0.05\), and improvement in direction over all three encoder controls.
  The pooled effect-size, dataset-direction, factor, and necessity criteria
  remain in force. Different good seeds cannot satisfy different halves of
  the claim.
- Small-noise criteria are assessed in both the actual-library and primary
  common-readout assays, and in post-DSReg factor grading. They gate a robust
  full-positive claim; a failure can still leave fragile clean-image evidence.
- A shuffled library matches a clean learned library only when both accuracy
  and necessity criteria match. A shuffled encoder's clean fresh-readout score
  is descriptive and need not fail.
- Code and predictions use globally source-standardized outcome units. NMSE
  is unchanged by that affine unit convention. Files include the global
  source mean and scale; raw-unit MSE is standardized MSE times that scale
  squared.
- No input or intermediate forward clipping is used. Gradient clipping and
  smooth bounded mechanism parameters implement the approved optimization
  controls. Code calibration has only frozen training/calibration statistics.
- CPU and wall time, encoder row counts, route-candidate counts, and analytical
  arithmetic estimates are recorded. The estimates include encoder matrix
  operations and binary/ridge operations, including diagnostic backwards;
  they exclude trigonometry, sorting, validation, and statistics. They are not
  exact hardware FLOPs or grounds to claim equal compute between arms.
- Every worker exception is preserved with its traceback and source hashes.
  Other jobs in that stage finish; downstream campaign stages abort with a
  durable failure report. A failed job is not silently retried or excluded.
  Diagnosing a software error would require an explicit recorded correction
  and consistent treatment of affected runs, not changing loss settings until
  a favorable score appears.

The separate private grader starts only after the main checkpoints and
prediction archives are complete and hashed. Its supplied-factor diagnostic
never becomes an image-learning result or a main-model selection signal.
