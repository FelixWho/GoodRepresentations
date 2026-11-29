from itertools import combinations, permutations

import torch


def signs(z):
    return (z >= 0).float() * 2 - 1


def patterns(z):
    bits = (z >= 0).long()
    return bits @ (2 ** torch.arange(z.size(-1)))


def evaluate_contract(z, other):
    counts = torch.bincount(patterns(z), minlength=2**z.size(-1))
    freq = counts / len(z)
    metrics = dict(vertex_error=(z.square()-1).square().mean().item(),
                   occupancy=int((counts > 0).sum()),
                   tv=0.5 * (freq - 1/len(freq)).abs().sum().item(),
                   alignment=(z-other).square().sum(-1).mean().item(),
                   stability=(patterns(z) == patterns(other)).float().mean().item())
    return metrics, freq.tolist()


def probe(x, y, xt, yt):
    mean, scale = x.mean(0), x.std(0).clamp_min(1e-5)
    x = (x - mean) / scale
    gram = x.T @ x
    gram.diagonal().add_(0.001 * len(x))
    bias = y.mean(0)
    weights = torch.linalg.solve(gram, x.T @ (y-bias))
    return (signs(((xt-mean)/scale) @ weights + bias) == yt).float().mean().item()


def quadratic(z):
    pairs = [z[:, i]*z[:, j] for i, j in combinations(range(z.size(1)), 2)]
    return torch.cat([z, torch.stack(pairs, 1)], 1)


def factor_scores(zfit, ztest, labels):
    k = labels.size(1)
    correlations = signs(zfit).T @ labels / len(labels)
    assignment = max(permutations(range(k)), key=lambda p: correlations[list(p), range(k)].abs().sum().item())
    orientation = signs(correlations[list(assignment), range(k)])
    recovered = signs(ztest[:, list(assignment)]) * orientation
    metrics = dict(coordinate=(recovered == labels).float().mean().item(),
                   linear=probe(zfit, labels, ztest, labels),
                   quadratic=probe(quadratic(zfit), labels, quadratic(ztest), labels))
    return metrics, (signs(ztest).T @ labels / len(labels)).tolist()


def edge_scores(state_means, oracle, graph):
    signs_by_state = signs(state_means)
    changed = (signs_by_state[:, None] != signs_by_state[None, :]).sum(-1)[oracle]
    hist = torch.bincount(changed, minlength=state_means.size(-1)+1) / len(changed)
    metrics = dict(edge_preserved=hist[1].item(), changed_mean=changed.float().mean().item())
    if graph.any():
        overlap = (graph & oracle).sum().item()
        metrics.update(precision=overlap/graph.sum().item(), recall=overlap/oracle.sum().item())
    return metrics, hist.tolist()


@torch.inference_mode()
def evaluate(model, states, clean, noise, graph, seed, final):
    device = clean.device
    reps = 64 if final else 16
    x = clean.repeat_interleave(reps, 0)
    labels = states.repeat_interleave(reps, 0)
    rng = torch.Generator(device=device).manual_seed(seed)
    def encode_view():
        return model(x + noise*torch.randn(x.shape, device=device, generator=rng)).cpu()
    z, other = encode_view(), encode_view()
    metrics, frequencies = evaluate_contract(z, other)
    details = {"frequencies": frequencies}
    if final and z.size(1) == 4:
        fit = encode_view()
        factors, matrix = factor_scores(fit, z, labels)
        oracle = (states[:, None] != states[None, :]).sum(-1) == 1
        edges, hist = edge_scores(z.reshape(len(states), reps, -1).mean(1), oracle, graph)
        metrics.update(factors, **edges)
        details.update(matrix=matrix, changed_hist=hist)
    if final and z.size(1) == 2:
        details.update(points=z[::4].tolist(), state_ids=torch.arange(len(states)).repeat_interleave(reps)[::4].tolist())
    return metrics, details
