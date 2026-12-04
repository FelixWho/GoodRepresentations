# Two-Room

Move the red dot through the doorway to the goal. This is the
`swm/TwoRoom-v1` simulator used by LeWM.

From the repository root, render an episode with the built-in expert policy.
The green dot marks the goal in this preview.

```bash
python -m pip install gymnasium numpy torch pillow
python -m common.datasets.tworooms two-room.gif --seed 2
```

To get a single RGB frame after any action:

```python
from common.datasets.tworooms import TwoRoomEnv

env = TwoRoomEnv()
env.reset(seed=2)
env.step([1.0, 0.0])  # Move right.
pixels = env.render()  # 224 × 224 × 3, uint8
```

The simulator hides the goal marker by default. Use `render_target=True` to show it.
The [recorded LeWM trajectories](https://huggingface.co/datasets/quentinll/lewm-tworooms) are available separately.

The environment, variation spaces, and expert policy come from
[stable-worldmodel at `21446f1`](https://github.com/galilai-group/stable-worldmodel/tree/21446f1ede6d5284e981bd7b47f432b994e6d812/stable_worldmodel/envs/two_room)
under the [MIT license](LICENSE). Imports and small framework helpers were localized
so the simulator runs without the full training package.
