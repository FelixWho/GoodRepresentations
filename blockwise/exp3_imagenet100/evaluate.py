import torch

from blockwise.exp2_cifar.probes import knn_accuracy, linear_accuracy
from blockwise.exp3_imagenet100.data import dataset, loader


@torch.no_grad()
def features(backbone, images, cfg):
    bank, labels = [], []
    for batch, target in loader(images, cfg):
        bank.append(backbone(batch.cuda(non_blocking=True)).float())
        labels.append(target)
    return torch.cat(bank), torch.cat(labels).cuda()


def evaluate(backbone, root, cfg):
    backbone.eval().requires_grad_(False)
    train, labels = features(backbone, dataset(root, "train"), cfg)
    rng = torch.Generator().manual_seed(2026)
    heldout = torch.zeros(len(labels), dtype=torch.bool)
    train_labels = labels.cpu()
    for label in range(100):
        members = (train_labels == label).nonzero().flatten()
        shuffled = members[torch.randperm(len(members), generator=rng)]
        heldout[shuffled[:round(0.1 * len(members))]] = True
    heldout = heldout.cuda()
    scores = {}
    for ridge in (0.001, 0.01, 0.1):
        scores[ridge] = linear_accuracy(train[~heldout], labels[~heldout], train[heldout],
                                        labels[heldout], ridge)
    best = max(scores, key=scores.get)
    val, targets = features(backbone, dataset(root, "val"), cfg)
    return {"probe_ridge": best, "internal_accuracy": scores,
            "linear_top1_pct": 100 * linear_accuracy(train, labels, val, targets, best),
            "knn20_pct": 100 * knn_accuracy(train, labels, val, targets, 20)}
