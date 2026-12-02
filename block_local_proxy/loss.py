"""Block-local view prediction and blockwise Gaussian matching."""
import torch
from torch import nn

from common.sigreg import sigreg


class BlockLocalPredictor(nn.Module):
    def __init__(self, dim, block_size, action_dim=0):
        super().__init__()
        if block_size < 1 or dim % block_size or action_dim < 0:
            raise ValueError("Invalid block partition or action dimension")
        self.dim, self.block_size, self.action_dim = dim, block_size, action_dim
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(block_size + action_dim, 4 * block_size), nn.GELU(),
                          nn.Linear(4 * block_size, block_size))
            for _ in range(dim // block_size)
        ])

    def forward(self, z, action=None):
        if z.ndim != 2 or z.size(1) != self.dim:
            raise ValueError("Expected one view of shape [batch, dim]")
        if self.action_dim == 0 and action is not None:
            raise ValueError("Static-view runs take no actions")
        if self.action_dim and (action is None or action.shape != (len(z), self.action_dim)):
            raise ValueError("Expected one action per example with the configured action dimension")
        outputs = []
        for head, block in zip(self.blocks, z.split(self.block_size, dim=-1)):
            inputs = block if action is None else torch.cat((block, action), dim=-1)
            outputs.append(head(inputs))
        return torch.cat(outputs, dim=-1)

    def loss_terms(self, z, projections_per_block, projection_rng):
        z = z.float()
        prediction = 0.25 * (self(z[0]) - z[1]).square().mean()
        reg = sigreg(z, projections_per_block, block_size=self.block_size, generator=projection_rng)
        return prediction, reg
