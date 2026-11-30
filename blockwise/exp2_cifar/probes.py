import torch
from torch.nn import functional as F


def stratified_indices(labels, fraction, seed):
    rng = torch.Generator().manual_seed(seed)
    classes, counts = labels.unique(sorted=True, return_counts=True)
    # CIFAR classes are balanced. Randomize which classes receive one extra label.
    if not torch.all(counts == counts[0]):
        raise ValueError("expected balanced CIFAR classes")
    total = round(len(labels) * fraction)
    per_class, extra = divmod(total, len(classes))
    if per_class < 1 or total > len(labels):
        raise ValueError("fraction must sample every class without replacement")
    order = torch.randperm(len(classes), generator=rng)
    indices = []
    for i, label in enumerate(classes[order]):
        members = torch.where(labels == label)[0]
        count = per_class + int(i < extra)
        indices.append(members[torch.randperm(len(members), generator=rng)[:count]])
    return torch.cat(indices)


def linear_accuracy(train, labels, query, targets, ridge, classes=100):
    """Frozen, standardized features; least-squares classifier with an unpenalized intercept."""
    mean = train.mean(dim=0)
    scale = train.std(dim=0, unbiased=False).clamp_min(1e-6)
    x = (train - mean) / scale
    y = F.one_hot(labels, classes).to(x.dtype)
    bias = y.mean(dim=0)
    gram = x.T @ x / len(x)
    gram.diagonal().add_(ridge)
    weights = torch.linalg.solve(gram, x.T @ (y - bias) / len(x))
    predictions = ((query - mean) / scale) @ weights + bias
    return (predictions.argmax(1) == targets).float().mean().item()


def knn_accuracy(train, labels, query, targets, k, classes=100):
    bank = F.normalize(train, dim=1)
    predictions = []
    for batch in F.normalize(query, dim=1).split(128):
        neighbors = (batch @ bank.T).topk(k, dim=1).indices
        votes = F.one_hot(labels[neighbors], classes).sum(dim=1)
        predictions.append(votes.argmax(dim=1))
    return (torch.cat(predictions) == targets).float().mean().item()


def evaluate_features(train, labels, query, targets, cfg, detailed):
    scores = {"linear_100": linear_accuracy(train, labels, query, targets, cfg.probe_ridge)}
    if detailed:
        scores["knn"] = knn_accuracy(train, labels, query, targets, cfg.neighbors)
        for percent in (1, 10):
            accuracies = []
            for repeat in range(cfg.label_repeats):
                idx = stratified_indices(labels, percent / 100, cfg.split_seed + repeat)
                acc = linear_accuracy(train[idx], labels[idx], query, targets, cfg.probe_ridge)
                accuracies.append(acc)
                scores[f"linear_{percent}_repeat{repeat}"] = acc
            scores[f"linear_{percent}"] = sum(accuracies) / len(accuracies)
            scores[f"n_{percent}"] = len(idx)
    scores["n_100"] = len(labels)
    return scores
