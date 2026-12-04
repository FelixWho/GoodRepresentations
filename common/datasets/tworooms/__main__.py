"""Save a Two-Room expert trajectory as an animated GIF."""
import argparse
from pathlib import Path

from PIL import Image

from . import ExpertPolicy, TwoRoomEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Path to the output GIF")
    parser.add_argument("--seed", type=int, default=2)
    args = parser.parse_args()

    env = TwoRoomEnv(render_target=True)
    policy = ExpertPolicy(seed=args.seed)
    policy.set_env(env)
    _, info = env.reset(seed=args.seed)
    frames = [Image.fromarray(env.render())]
    for _ in range(100):
        _, _, reached, truncated, info = env.step(policy.get_action(info))
        frames.append(Image.fromarray(env.render()))
        if reached or truncated:
            break
    env.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.output, format="GIF", save_all=True, append_images=frames[1:],
                   duration=1000 // env.metadata["render_fps"], loop=0)
    print(args.output)


if __name__ == "__main__":
    main()
