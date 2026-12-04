# Action-conditioned JEPA on Two-Room, Push-T and OGBench Cube

Compare the authors' SIGReg with a custom embedding regularizer using the
[pinned LeWM engine](../../third_party/lewm/UPSTREAM.md). Training uses the
released trajectories, a 192-dimensional embedding, batch size 128 and 10
epochs. Each clip contains four frames spaced five simulator moves apart.
Two-Room uses one frame of history. Push-T and Cube use three frames with causal
attention. All three predict the next embedding at each of the three positions and
add 0.1 times the regularizer, evaluated across the batch at each of the four
frame positions. Gradients flow through the predicted and target embeddings.
A seed controls the model
initialization, data split and training. Evaluation uses seed 42 across runs.

## Setup

From the GoodRepresentations root, use a separate Python 3.11 environment
with a matching CUDA-enabled PyTorch and torchvision on the pod.

```bash
python -m pip install -r experiments/lewm/requirements.txt
export STABLEWM_HOME=/workspace/lewm
mkdir -p "$STABLEWM_HOME/datasets"
```

Place the extracted [official Two-Room HDF5](https://huggingface.co/datasets/quentinll/lewm-tworooms)
at `$STABLEWM_HOME/datasets/tworoom.h5`. Both training and planning read this
file. The [local simulator](../../common/datasets/tworooms/README.md) is
available for inspecting scenes. Generating replacement training data is unnecessary.

### Push-T on a pod

Download the [official Push-T trajectories](https://huggingface.co/datasets/quentinll/lewm-pusht)
once on the pod. With the `STABLEWM_HOME` setting above, both training and
planning read the resulting HDF5 file from the shared volume. The archive
streams directly into `zstd`.

```bash
set -o pipefail
data="$STABLEWM_HOME/datasets/pusht_expert_train.h5"
curl -fL 'https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/655cd446b9929369d7d406001da85c15d1457850/pusht_expert_train.h5.zst' \
  | zstd -dc > "$data.part" && mv "$data.part" "$data"
```

Run either method from the repository root. Both save a checkpoint each epoch.
After epoch 10, CEM runs 30 rounds per plan on 50 start–goal pairs (seed 42).
The run directory contains `pusht_results.txt` and an MP4 per goal.

```bash
python -m experiments.lewm.run pusht --seed 0
python -m experiments.lewm.run pusht --regularizer custom --loss dsr.loss.regularizer --seed 0
```

### OGBench Cube on a pod

Use LeWM's single-cube pick-and-place trajectories. The official compressed
archive is 46.2 GB. Stream it into the dataset directory on the pod and
allow space for the extracted HDF5 and checkpoints. [Official Cube dataset](https://huggingface.co/datasets/quentinll/lewm-cube/tree/f6fe469578297a910bd4c88b9857f572908d7a34)

```bash
python -m pip install 'ogbench==1.2.2'
export MUJOCO_GL=egl
set -o pipefail
data="$STABLEWM_HOME/datasets/ogbench/cube_single_expert.h5"
mkdir -p "$(dirname "$data")"
curl -fL 'https://huggingface.co/datasets/quentinll/lewm-cube/resolve/f6fe469578297a910bd4c88b9857f572908d7a34/cube_single_expert.tar.zst' \
  | zstd -dc | tar -xO --wildcards --no-anchored 'cube_single_expert.h5' > "$data.part" && mv "$data.part" "$data"
```

Training reads pixels and actions. Planning restores the recorded simulator
state and uses the future cube pose to set the goal. It evaluates 50
start–goal pairs with 10 CEM rounds, a 25-move goal offset and a 50-move
budget. The run saves one checkpoint per epoch and writes the final planning
results to `ogb_cube_results.txt`. [LeWM planning protocol](https://arxiv.org/html/2603.19312v3#A6.SS1)

```bash
python -m experiments.lewm.run cube --seed 0
python -m experiments.lewm.run cube --regularizer custom --loss dsr.loss.regularizer --seed 0
```

## How the Two-Room baseline matches LeWM

| Setting | This Two-Room run | Public release |
| --- | --- | --- |
| SIGReg | Paper weight 0.1, 1,024 directions shared across time, 17 integration points on [0, 3] | Same SIGReg implementation. The training YAML sets the weight to 0.09. |
| Training clips and history | Four observed frames, one frame of predictor history, three one-step predictions per clip | The loader ties clip length to history plus one. The published Two-Room checkpoint has three learned predictor positions. |
| Training duration | 10 epochs as specified for Two-Room | Shared training YAML defaults to 100. |
| CEM planning | 300 candidates, 30 elites, 10 rounds | Appendix D specifies 10 rounds for Two-Room. Appendix B and the shared solver YAML give 30. |

The four-frame, one-history setup follows the two separate specifications in
Appendix D and the adjacent-frame objective in Algorithm 3. The released
weights establish the predictor's capacity. The exact training command and
evaluation panels behind Figure 6 are unverified.
[Paper and Algorithm 3](https://arxiv.org/pdf/2603.19312v3#page=17) ·
[release config](../../third_party/lewm/config/train/lewm.yaml) ·
[Two-Room checkpoint](https://huggingface.co/quentinll/lewm-tworooms/tree/77adaae0bc31deab21c93740d1f8bb947cd0bdec).

Other training settings follow the release: a ViT-Tiny/14 on 224×224 RGB
images, AdamW with peak learning rate 0.00005 and weight decay 0.001, and a
random 90/10 split of trajectory windows. Training uses pixels and actions.
Planning draws from the entire dataset and uses recorded dot positions to
restore the simulator start and goal. Training and planning can share episodes.
We default to training seed 0. The shared release config uses 3072.

The baseline audit checked all 303 checkpoint entries against the released
architecture. Only the predictor position tensor changes shape when history
is set to one. Replaying the 60 actions of the first official episode reproduced
every recorded dot position. CPU checks exercised the training loss and gradients
on real clips and ran the public weights through a reduced CEM evaluation on
two real goals. The regression tests cover the loss, gradients,
rollout and protocol settings. Run them with
`python -m unittest experiments.lewm.test_integration` in the LeWM environment.

## Run

```bash
python -m experiments.lewm.run tworoom --regularizer sigreg --seed 0
```

For a custom regularizer, pass the dotted name of a function in your method's
existing module. It receives a float32 embedding matrix of shape
`[batch, 192]` and returns a differentiable scalar. The adapter calls it at
each time step, then averages those scalars. The upstream SIGReg path uses its
original 1,024 shared projection directions. This example uses the repo's
existing blockwise Gaussian regularizer with 8-coordinate blocks and
256 slices per block:

```bash
python -m experiments.lewm.run tworoom --regularizer custom --seed 0 \
  --loss common.sigreg.sigreg --loss-kwargs '{"block_size":8,"num_projections":256}'
```

For DSR-V with the same Two-Room settings, use the standalone batch loss:

```bash
python -m experiments.lewm.run tworoom --regularizer custom --loss dsr.loss.regularizer \
  --seed 0 --output experiments/lewm/results/dsr
```

DSR-V defaults to order 2. For order 3, add `--loss-kwargs '{"order":3}'`
and use `--output experiments/lewm/results/dsr3`. For order 4, use
`--loss-kwargs '{"order":4}'` and `--output experiments/lewm/results/dsr4`.
These extend the same Hermite expansion before squaring the error. Order 3
couples the first and third terms, and order 4 also couples the second and fourth.

Store separate custom comparisons under different `--output` roots.

The DSR command above saves `weights_epoch_1.pt` through `weights_epoch_10.pt`
in `experiments/lewm/results/dsr/tworoom/custom/seed-0/`. Each file contains
the full encoder and projector (`f`), the action encoder, the predictor and
its output projector (`g`), including their normalization buffers. To inspect
an epoch, load its file with the accompanying `config.json`. For example,
from the repository root:

```python
from pathlib import Path
import sys
from experiments.lewm.run import UPSTREAM
from stable_worldmodel.wm.utils import load_pretrained

sys.path.insert(0, str(UPSTREAM))
run = Path("experiments/lewm/results/dsr/tworoom/custom/seed-0").resolve()
model = load_pretrained(str(run / "weights_epoch_3.pt")).eval()
```

The default runs training and planning. Two-Room also runs its action-pair
and effective-rank diagnostics. Use `--stage train`, `--stage plan` or,
for Two-Room, `--stage diagnostics` to run one part. Evaluation stages
reload the epoch-10 checkpoint. Outputs are under
`experiments/lewm/results/<dataset>/<regularizer>/seed-<seed>/` by default.
Each run saves the resolved training configuration, environment information
and installed package versions alongside its checkpoints.

## Two-Room evaluation

- **Success rate.** Upstream CEM evaluates 50 dataset start–goal pairs. Each
  round samples 300 plans and keeps 30. We use 10 rounds for Two-Room as
  reported in [Appendix D](https://arxiv.org/html/2603.19312v3#A4).
  The released shared solver config defaults to 30. The official evaluator
  writes success rate, episode IDs, start and goal steps, individual outcomes
  and the evaluation config to `tworoom_results.txt`. With 50 goals, one
  success changes the score by two percentage points. Figure 6 reports 87%.
- **Action-pair accuracy.** For each of 512 newly seeded simulator scenes,
  compare two five-move alternatives from the same start. Each raw action
  component is uniform on [-1, 1]. The model ranks predicted endpoints by
  squared embedding distance to the goal. The simulator ranks actual endpoints
  by Euclidean distance from the dot to the goal, stopping a sequence early
  on success. Simulator ties within 0.000001 pixels are excluded; model ties
  earn half credit. `action_pairs.csv` stores the distances, scores and credits.
- **Effective rank.** On those same 512 starting images, report the covariance
  participation ratio, (sum of eigenvalues) squared divided by the sum of
  squared eigenvalues. Constant embeddings score zero. Both diagnostic
  summaries are written to `diagnostics.json`.
