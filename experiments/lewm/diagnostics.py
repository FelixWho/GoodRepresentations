"""Fixed-seed Two-Room probes for action ranking and embedding effective rank."""
import csv
import json

import numpy as np
import torch


def effective_rank(embeddings):
    """Participation ratio of the centered sample covariance."""
    x = embeddings.double()
    x = x - x.mean(0)
    covariance = x.T @ x
    squared_norm = covariance.square().sum().item()
    return covariance.trace().item() ** 2 / squared_norm if squared_norm else 0.0


def sample_pair(env, seed):
    # Reset to the same scene before executing each five-move alternative.
    rng = np.random.default_rng([seed, 1])
    actions = rng.uniform(-1, 1, size=(2, 5, 2)).astype(np.float32)
    distances = []
    for index, block in enumerate(actions):
        env.reset(seed=seed)
        if index == 0:
            start = torch.from_numpy(env.render()).permute(2, 0, 1)
            goal = env._target_img.clone()
        for action in block:
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        distances.append(info["distance_to_target"])
    return start, goal, actions, distances


@torch.inference_mode()
def evaluate(checkpoint, cfg, run_dir, count=512, batch_size=32):
    from sklearn.preprocessing import StandardScaler
    from stable_worldmodel.envs.two_room import TwoRoomEnv
    from stable_worldmodel.wm.utils import load_pretrained
    from third_party.lewm.eval import get_dataset, img_transform

    device = cfg.solver.device
    model = load_pretrained(str(checkpoint)).to(device).eval()
    transform = img_transform(cfg)
    # Match the raw-action to model-action normalization used in CEM evaluation.
    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    raw = dataset.get_col_data("action")
    scaler = StandardScaler().fit(raw[np.isfinite(raw).all(axis=1)])

    env = TwoRoomEnv()
    embeddings, rows, credits = [], [], []
    for offset in range(0, count, batch_size):
        seeds = range(cfg.seed + offset, cfg.seed + min(count, offset + batch_size))
        samples = [sample_pair(env, seed) for seed in seeds]
        starts, goals, actions, distances = zip(*samples)
        frames = transform(torch.stack(starts + goals)).to(device)
        z, target = model.encode({"pixels": frames[:, None]})["emb"].chunk(2)
        embeddings.append(z[:, 0].cpu())

        actions = np.stack(actions)
        normalized = scaler.transform(actions.reshape(-1, 2)).astype(np.float32)
        blocks = torch.from_numpy(normalized).reshape(-1, 1, 10).to(device)
        pred = model.predict(z.repeat_interleave(2, dim=0), model.action_encoder(blocks))
        cost = (pred.reshape(len(samples), 2, -1) - target).square().sum(-1).cpu().numpy()
        for seed, actual, predicted in zip(seeds, distances, cost):
            if not np.isfinite(predicted).all():
                raise ValueError(f"Non-finite prediction for scene {seed}")
            credit = None
            if not np.isclose(actual[0], actual[1], rtol=0, atol=1e-6):
                if predicted[0] == predicted[1]:
                    credit = 0.5
                else:
                    credit = float(np.argmin(actual) == np.argmin(predicted))
                credits.append(credit)
            rows.append((seed, *actual, *predicted, credit))
    env.close()
    summary = {
        "seed": cfg.seed, "pairs": len(rows), "scored_pairs": len(credits),
        "action_pair_accuracy": float(np.mean(credits)) if credits else None,
        "effective_rank": effective_rank(torch.cat(embeddings)),
    }
    with (run_dir / "action_pairs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene_seed", "distance_a", "distance_b", "model_cost_a", "model_cost_b", "credit"])
        writer.writerows(rows)
    (run_dir / "diagnostics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
