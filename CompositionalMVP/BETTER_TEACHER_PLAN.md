# Stronger teacher, unchanged static student objective

No next-step prediction, temporal targets, or forecasting evaluation is used.
The student objective, unit-variance reference normalization, architecture,
four rules, budgets (3 and 5), paired initializations, and 4,000-step budget
are imported unchanged from `static_encoder.py`.

## Teacher change

Train a denoising autoencoder independently of the student and the permitted
composition rules. Its 96-96-unit encoder produces eight normalized quantities;
a 96-96-unit neural reconstruction network restores the twelve clean observed
measurement channels. It never predicts or receives the hidden factors.

Training uses clean observations with known synthetic corruptions: 0.01
measurement noise and two independent nuisance channels. Loss is clean
measurement reconstruction MSE + normalized-view disagreement + 0.02 times
the mean squared deviation of latent covariance from identity. Shared
training-reference statistics normalize both views, with no gain or epsilon.
The covariance term discourages duplicate teacher channels; it does not impose
a square-free algebra or known factors. Teacher checkpoints are selected by
the same unlabeled loss on independent broad-range validation observations.

Each of the two observation maps and seeds 0,1,2 receives one teacher trained
for 8,000 Adam updates at learning rate 0.002, batch size 256. Teacher pretraining
uses 32,768 independent snapshots over the FULL factor range. This is separate
from all student examples. Student splits and examples are unchanged from the
previous static run. Thus combinations are held out FROM THE STUDENT, not from
teacher pretraining or the entire pipeline. This is pretrained-teacher
distillation, not whole-pipeline discovery of unseen combinations.

## Verification before student training

There are separate teacher-only validation sets: 4,096 full-range examples and
2,048 examples in the student's held-out combination region. No student test
examples are used for teacher checkpointing or these gates.

All six frozen teachers must pass ALL checks below before any student is fit:

- Clean measurement reconstruction NMSE <= 0.01 on both validation sets.
- Factor recovery through the learned observation-reconstruction network and
  known simulator observation inverse: mean R² >= 0.98 and each factor >= 0.95
  on both sets. The inverse and factors are used only for verification; they
  never enter teacher optimization. This checks retained information, not
  teacher disentanglement.
- Actual balanced target view-disagreement MSE <= 0.01 on both sets, and
  disagreement from changing nuisance channels alone <= 0.005.
- Finite, safely invertible teacher covariance during target balancing.

The teacher's own reconstruction network provides an independently learned
way to recover observations from its latent representation. Since the simulator
retains its physical factors in a known invertible measurement subspace, its
reconstruction can be graded against the true factors without fitting factor
labels or assuming that individual teacher coordinates are disentangled.
All actual student targets are the eight learned latent features, balanced by
training-only whitening, not the twelve restored measurements or true factors.

No failed seed is silently dropped. A failed gate stops the student stage;
any recipe revision must be recorded as a new attempt with all seeds retained.
After gates pass, evaluate teacher probes on the original student splits,
cache same-snapshot targets, freeze teacher weights, and run all 48 students.

## Audit and interpretation

Verify target caches against the saved frozen teachers, paired student
initializations, unit reference variance, affine feature-rank floors, source
hashes, and all gate results. Retain teacher and student histories, data,
normalization, checkpoints, per-seed metrics, correlations, covariance
eigenvalues, and readout norms. Include teacher product-readout baselines.

Factor labels remain evaluation-only for both training stages. Retaining
information is separate from linear accessibility or single-coordinate factor
recovery. Student reconstruction, current-variable recovery, and transfer to
the student-held-out combinations must be reported separately. Improving the
teacher is not a reason to change the student objective or claim identifiability.
