import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.datasets import CIFAR100
from torchvision.models import resnet18

from blockwise.exp1_contract.metrics import contract_metrics
from blockwise.exp2_cifar.probes import evaluate_features, stratified_indices


class TwoViews:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image):
        return self.transform(image), self.transform(image)


class ImageEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.backbone.maxpool = nn.Identity()
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, dim))

    def forward(self, x):
        return self.head(self.backbone(x))


class CifarTask:
    def __init__(self, cfg):
        self.cfg = cfg
        self.encoder = ImageEncoder(cfg.dim)
        normalize = T.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        self.clean = T.Compose([T.ToTensor(), normalize])
        augment = T.Compose([
            T.RandomResizedCrop(32, scale=(0.2, 1.0)), T.RandomHorizontalFlip(),
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            T.RandomGrayscale(p=0.2), T.ToTensor(), normalize,
        ])
        train = CIFAR100(cfg.data_root, train=True, transform=TwoViews(augment), download=True)
        labels = torch.tensor(train.targets)
        val = stratified_indices(labels, 0.10, cfg.split_seed)
        keep = torch.ones(len(labels), dtype=torch.bool)
        keep[val] = False
        self.train_idx = torch.where(keep)[0].tolist()
        self.val_idx = val.sort().values.tolist()
        self.pretrain = self.loader(Subset(train, self.train_idx), training=True)
        self.steps_per_epoch = len(self.pretrain)
        if not self.steps_per_epoch:
            raise ValueError("batch size exceeds CIFAR pretraining split")

    def loader(self, dataset, training=False):
        cfg = self.cfg
        return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=training,
                          drop_last=training, num_workers=cfg.workers,
                          generator=torch.Generator().manual_seed(cfg.seed + 1000),
                          persistent_workers=training and cfg.workers > 0)

    def batches(self):
        while True:
            for views, _ in self.pretrain:
                yield views

    @torch.no_grad()
    def features(self, dataset):
        backbone, head, labels = [], [], []
        for images, targets in self.loader(dataset):
            features = self.encoder.backbone(images.to(self.cfg.device))
            head.append(self.encoder.head(features).cpu())
            backbone.append(features.cpu())
            labels.append(targets)
        return (torch.cat(backbone), torch.cat(head)), torch.cat(labels)

    def evaluate(self, split, detailed):
        cfg = self.cfg
        clean_train = CIFAR100(cfg.data_root, train=True, transform=self.clean)
        bank, labels = self.features(Subset(clean_train, self.train_idx))
        if split == "validation":
            heldout = Subset(clean_train, self.val_idx)
        else:
            heldout = CIFAR100(cfg.data_root, train=False, transform=self.clean)
        query, targets = self.features(heldout)
        metrics = {}
        for name, train, test in zip(("backbone", "head"), bank, query):
            scores = evaluate_features(train, labels, test, targets, cfg, detailed)
            metrics.update({f"{name}_{key}": value for key, value in scores.items()})
        if detailed:
            seed = cfg.split_seed + (10000 if split == "validation" else 20000)
            indices = torch.randperm(len(targets), generator=torch.Generator().manual_seed(seed))
            geometry, _ = contract_metrics(query[1][indices[:cfg.eval_samples]], cfg, seed + 1)
            metrics.update(geometry)
        return metrics, None
