from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    dataset: str
    method: str = "full"
    seed: int = 0
    dim: int = 128
    block: int = 8
    weight: float = 0.05
    mu: float = 0.0
    mean_weight: float = 1.0
    covariance_weight: float = 100.0
    projections: int = 256
    budget: str = "steps"
    steps: int = 2000
    epochs: int = 100
    seconds: float = 60.0
    checkpoints: int = 4
    batch_size: int = 256
    lr: float = 0.001
    device: str = "cuda"
    workers: int = 4
    data_root: str = "data"
    split_seed: int = 2026
    eval_samples: int = 512
    eval_projections: int = 128
    probe_ridge: float = 0.01
    neighbors: int = 20
    label_repeats: int = 3

    def __post_init__(self):
        if self.dataset not in ("laplace", "cifar100") or self.budget not in ("steps", "time"):
            raise ValueError("unknown dataset or budget")
        if self.method not in ("full", "block", "block_cov", "moments"):
            raise ValueError("unknown regularizer")
        if self.dim < 8 or self.dim % 8 or self.block < 1 or self.dim % self.block:
            raise ValueError("width must support the evaluation blocks of 8 and the training blocks")
        blocks = self.dim // self.block if self.method in ("block", "block_cov") else 1
        if self.projections < 1 or self.projections % blocks:
            raise ValueError("the total projection budget must divide evenly among blocks")
        if min(self.epochs, self.steps, self.checkpoints, self.label_repeats,
               self.neighbors, self.eval_projections) < 1:
            raise ValueError("counts must be positive")
        if min(self.batch_size, self.eval_samples) < 2 or self.seconds <= 0 or self.workers < 0:
            raise ValueError("invalid batch size, evaluation size, time budget, or worker count")
        if min(self.weight, self.mu, self.mean_weight, self.covariance_weight) < 0:
            raise ValueError("regularization strengths must be nonnegative")
        if self.lr <= 0 or self.probe_ridge <= 0:
            raise ValueError("learning rate and probe ridge must be positive")


SIGREG_WEIGHTS = (0.01, 0.05, 0.2)


def method_grid(base, methods):
    for method in methods:
        if method == "moments":
            for mean_weight, covariance_weight in ((0.5, 25.), (1., 100.), (2., 400.)):
                yield replace(base, method=method, mean_weight=mean_weight,
                              covariance_weight=covariance_weight)
        else:
            for weight in SIGREG_WEIGHTS:
                yield replace(base, method=method, weight=weight,
                              mu=1.0 if method == "block_cov" else 0.0)
