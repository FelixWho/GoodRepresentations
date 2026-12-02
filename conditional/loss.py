"""Joint Gaussian innovations from a triangular quadratic conditional mean."""
import torch
from torch import nn

from common.sigreg import sigreg


class ConditionalInnovations(nn.Module):
    def __init__(self, dim, variance_floor=0.25):
        super().__init__()
        self.variance_floor = variance_floor
        previous = torch.arange(dim - 1)
        outputs = torch.arange(1, dim)[:, None]
        p, q = torch.triu_indices(dim - 1, dim - 1)
        self.register_buffer("p", p)
        self.register_buffer("q", q)
        self.register_buffer("linear_mask", previous < outputs)
        self.register_buffer("quadratic_mask", q < outputs)
        self.bias = nn.Parameter(torch.zeros(dim - 1))
        self.linear = nn.Parameter(torch.zeros(dim - 1, dim - 1))
        self.quadratic = nn.Parameter(torch.zeros(dim - 1, len(q)))
        self.sigma2_tail = nn.Parameter(torch.ones(dim - 1))

    def innovations(self, z):
        z = z.float()
        products = z[..., self.p] * z[..., self.q]
        mean = (self.bias + z[..., :-1] @ (self.linear * self.linear_mask).T
                + products @ (self.quadratic * self.quadratic_mask).T)
        tail = (z[..., 1:] - mean) / self.sigma2_tail.sqrt()
        return torch.cat((z[..., :1], tail), dim=-1)

    def forward(self, z, projections, projection_rng):
        z = z.float()
        if not self.sigma2_tail.isfinite().all().item():
            raise FloatingPointError("Nonfinite conditional variance")
        raw = z.mean(1).square() + (z.var(1, unbiased=False) - 1).square()
        return sigreg(self.innovations(z), projections, generator=projection_rng) + raw.mean()

    @torch.no_grad()
    def project_parameters(self):
        self.sigma2_tail.clamp_(self.variance_floor, 1.0)
