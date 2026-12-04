"""Loss configuration and dispatch for the fixed two-dataset comparison."""
from torch import nn

from block_local_proxy.loss import BlockLocalPredictor
from blockwise.shared.objective import blockwise_sigreg_terms
from common.sigreg import DEFAULT_NUM_PROJECTIONS, full_sigreg_terms
from conditional.loss import ConditionalInnovations
from dsr.loss import regularizer as dsr
from energy.loss import regularizer as energy
from interaction.loss import regularizer as interaction
from kwise2.loss import regularizer as kwise2


METHODS = ("sigreg_full", "kwise2", "interaction", "energy", "conditional", "block_local_proxy",
           "dsr", "dsr3", "dsr4")
CIFAR_BLOCK_SIZES = {"blockwise_b4": 4, "blockwise_b8": 8}


def settings(method, dim):
    if dim not in (6, 32):
        raise ValueError("Expected a 6- or 32-dimensional projector")
    if method in CIFAR_BLOCK_SIZES:
        if dim != 32:
            raise ValueError("Use experiments.shapes3d_sweeps.run for blockwise Shapes3D")
        width = CIFAR_BLOCK_SIZES[method]
        return dict(block_size=width, projections_per_block=DEFAULT_NUM_PROJECTIONS // (dim // width))
    small = dim == 6
    block = 2 if small else 8
    by_method = {
        "sigreg_full": dict(projections=256),
        "dsr": {},
        "dsr3": dict(order=3),
        "dsr4": dict(order=4),
        "kwise2": dict(pairs=15 if small else 32, projections_per_pair=16 if small else 8),
        "interaction": dict(group_count=15 if small else 64),
        "energy": dict(block_size=block, directions=32),
        "conditional": dict(variance_floor=0.25, projections=256),
        "block_local_proxy": dict(block_size=block, projections_per_block=85 if small else 64, action_dim=0),
    }
    return by_method[method]


class Objective(nn.Module):
    def __init__(self, method, dim, options):
        super().__init__()
        self.method, self.options = method, options
        if method == "conditional":
            self.conditional = ConditionalInnovations(dim, options["variance_floor"])
        elif method == "block_local_proxy":
            self.predictor = BlockLocalPredictor(dim, options["block_size"], options["action_dim"])

    def forward(self, z, subset_rng, projection_rng, reference_rng):
        if z.ndim != 3 or z.size(0) != 2:
            raise ValueError("Expected embeddings with shape [2, batch, dim]")
        z = z.float()
        options = self.options
        if self.method == "block_local_proxy":
            return self.predictor.loss_terms(z, options["projections_per_block"], projection_rng)
        if self.method == "sigreg_full":
            return full_sigreg_terms(z, options["projections"], projection_rng)
        if self.method in CIFAR_BLOCK_SIZES:
            return blockwise_sigreg_terms(z, **options, generator=projection_rng)
        if self.method in ("dsr", "dsr3", "dsr4"):
            reg = dsr(z, **options)
        elif self.method == "kwise2":
            reg = kwise2(z, **options, subset_rng=subset_rng, projection_rng=projection_rng)
        elif self.method == "interaction":
            reg = interaction(z, **options, subset_rng=subset_rng)
        elif self.method == "energy":
            reg = energy(z, **options, reference_rng=reference_rng)
        elif self.method == "conditional":
            reg = self.conditional(z, options["projections"], projection_rng)
        else:
            raise ValueError(self.method)
        return (z - z.mean(dim=0, keepdim=True)).square().mean(), reg
