from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from blockwise.exp2_cifar.data import TwoViews


class UnlabeledViews(ImageFolder):
    def __getitem__(self, index):
        path, _ = self.samples[index]
        return self.transform(self.loader(path))


def dataset(root, split, pretrain=False):
    normalize = T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    if pretrain:
        if split != "train":
            raise ValueError("Pretraining requires the training split")
        transform = TwoViews(T.Compose([
            T.RandomResizedCrop(224, scale=(0.08, 1.0)),
            T.RandomApply([T.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
            T.RandomGrayscale(0.2),
            T.RandomApply([T.GaussianBlur(7, sigma=(0.1, 2.0))], p=0.5),
            T.RandomSolarize(128, p=0.2), T.RandomHorizontalFlip(),
            T.PILToTensor(),
        ]))
        images = UnlabeledViews(root / split, transform)
    else:
        transform = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), normalize])
        images = ImageFolder(root / split, transform)
    synsets = Path(__file__).with_name("imagenet100.txt").read_text().split()
    expected = {"train": 126689, "val": 5000}[split]
    if images.classes != sorted(synsets) or len(images) != expected:
        raise ValueError(f"Expected CMC ImageNet-100 {split} with {expected} images")
    return images


def loader(images, cfg, training=False):
    generator = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(images, batch_size=cfg.batch_size, shuffle=training, drop_last=training,
                      generator=generator, num_workers=cfg.workers, pin_memory=True)
