"""Continuous extension of the verified four-factor observation map."""
import hashlib
from itertools import combinations
import json

import torch

from hypercube.exp2_factorization.factor_response import RESULTS, load_inputs

DATASET = "hypercube/exp3_continuous"
INPUTS = RESULTS / "exp2_factorization" / "inputs"
NOISE_STD = 0.1


def terms(s):
    pairs = [s[..., i] * s[..., j] for i, j in combinations(range(4), 2)]
    return torch.cat((s, torch.stack(pairs, dim=-1)), dim=-1)


def load_mixing(seed, inputs=INPUTS):
    panel = inputs / f"seed-{seed}.pt"
    verification = json.loads((inputs / "replay_verification.json").read_text())
    if hashlib.sha256(panel.read_bytes()).hexdigest() != verification["panel_sha256"][panel.name]:
        raise ValueError(f"{panel} differs from the verified Experiment 2 input")
    states, clean = load_inputs(panel, seed, verification["generator_commit"])
    # The ten linear and pairwise terms are orthogonal on the 16 binary states.
    design = terms(states.double())
    mixing = design.T @ clean.double() / len(states)
    torch.testing.assert_close(design @ mixing, clean.double(), rtol=0, atol=5e-7)
    return mixing.float()


def mixing_digest(mixing):
    coefficients = mixing.detach().cpu().numpy().astype("<f4", copy=False)
    return hashlib.sha256(coefficients.tobytes()).hexdigest()


def sample_views(mixing, count, rng):
    """Return latent factors for evaluation and two independently noisy observations."""
    s = 2 * torch.rand(count, 4, generator=rng) - 1
    clean = terms(s) @ mixing
    noise = torch.randn(2, *clean.shape, generator=rng)
    return s, clean + NOISE_STD * noise
