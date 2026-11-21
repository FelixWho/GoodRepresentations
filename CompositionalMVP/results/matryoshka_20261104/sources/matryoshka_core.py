"""Patch-free nested encoder. This module has no access to semantic metadata."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int
    condition: str = "nested"
    seed: int = 0
    width: int = 64
    ports: int = 16
    reader_hidden: int = 512
    rank: int = 8
    eta: float = 0.05


def project_l1_rows(x: Tensor, radius: float = 1.0) -> Tensor:
    """Exact Euclidean projection, independently for every final-axis row."""
    shape = x.shape
    rows = x.reshape(-1, shape[-1])
    absolute = rows.abs()
    ordered = absolute.sort(dim=-1, descending=True).values
    cumulative = ordered.cumsum(-1) - radius
    positions = torch.arange(1, rows.shape[-1] + 1, device=x.device, dtype=x.dtype)
    active = ordered > cumulative / positions
    rho = active.sum(-1, keepdim=True).clamp(min=1) - 1
    threshold = cumulative.gather(-1, rho) / (rho.to(x.dtype) + 1)
    projected = rows.sign() * (absolute - threshold).clamp(min=0)
    return torch.where(absolute.sum(-1, keepdim=True) <= radius, rows, projected).reshape(shape)


def noise_bank(batch: int, width: int = 64, *, seed: Optional[int] = None,
               device="cpu", dtype=torch.float32, eta: float = .05) -> Tensor:
    # Seeded evaluation is reproducible across devices and widths: always draw64.
    # Training draws on the execution device; model construction is followed by
    # an independently seeded training noise stream in the campaign runner.
    if width > 64:
        raise ValueError("The approved maximum width is64")
    if seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        eps = torch.rand((batch, 32, 64), generator=generator, dtype=dtype)
        return ((eps[..., :width] * 2 - 1) * eta).to(device)
    return (torch.rand((batch, 32, 64), device=device, dtype=dtype)[..., :width] * 2 - 1) * eta


class TriangularCell(nn.Module):
    """Only lower-triangular coefficients exist as trainable parameters."""
    def __init__(self, width: int = 64, rank: int = 8):
        super().__init__()
        self.width, self.rank = width, rank
        row, col = torch.tril_indices(width, width)
        self.register_buffer("row", row)
        self.register_buffer("col", col)
        self.linear = nn.Parameter(torch.zeros(2, len(row)))
        self.bias = nn.Parameter(torch.zeros(width))
        if rank:
            self.products = nn.Parameter(torch.randn(2, rank, len(row)))
            self.mix = nn.Parameter(torch.randn(width, rank))
        else:
            self.register_parameter("products", None)
            self.register_parameter("mix", None)
        with torch.no_grad():
            self.linear[:, row == col] = .45
            if rank:
                self.mix.mul_(.1 / self.mix.abs().sum(-1, keepdim=True))
                dense = self._dense_products(width)
                dense = dense / dense.abs().sum(-1, keepdim=True)
                self.products.copy_(dense[:, :, row, col])
        self.project_()

    def _dense_linear(self, width: int):
        n = width * (width + 1) // 2
        index = self.row[:n] * width + self.col[:n]
        return self.linear.new_zeros((2, width * width)).scatter(
            1, index.expand(2, -1), self.linear[:, :n]).reshape(2, width, width)

    def _dense_products(self, width: int):
        n = width * (width + 1) // 2
        index = self.row[:n] * width + self.col[:n]
        return self.products.new_zeros((2, self.rank, width * width)).scatter(
            2, index.expand(2, self.rank, -1), self.products[:, :, :n]
        ).reshape(2, self.rank, width, width)

    def prepare(self, width: int):
        if not 0 < width <= self.width:
            raise ValueError("Invalid prefix")
        linear = self._dense_linear(width)
        products = None
        if self.rank:
            products = self._dense_products(width).permute(0, 2, 1, 3).reshape(2, width*self.rank, width)
        return linear, products, self.bias[:width], None if not self.rank else self.mix[:width]

    def forward(self, u: Tensor, v: Tensor, *, mode="full", prepared=None):
        if u.shape != v.shape:
            raise ValueError("Child interfaces differ")
        width = u.shape[-1]
        linear, products, bias, mix = self.prepare(width) if prepared is None else prepared
        # Older macOS MPS does not expose the newer strided-array linear API.
        # Explicit contiguous copies preserve the exact model and autograd.
        u, v = u.contiguous(), v.contiguous()
        main = F.linear(u, linear[0].contiguous()) + F.linear(v, linear[1].contiguous()) + bias
        if products is None:
            cross = torch.zeros_like(main)
        else:
            left = F.linear(u, products[0].contiguous()).reshape(*u.shape[:-1], width, self.rank)
            right = F.linear(v, products[1].contiguous()).reshape(*v.shape[:-1], width, self.rank)
            cross = (left * right * mix).sum(-1)
        if mode == "full":
            return main + cross
        if mode == "additive":
            return main
        if mode in ("product", "product_only"):
            return cross
        if mode == "product_grad":
            return main.detach() + cross
        if mode == "linear_grad":
            return main + cross.detach()
        raise ValueError(mode)

    @torch.no_grad()
    def project_(self, record=False):
        before = [p.detach().clone() for p in self.parameters()] if record else []
        dense = self._dense_linear(self.width)
        pieces = [dense[0], dense[1]]
        if self.rank:
            pieces.append(self.mix)
        pieces.append(self.bias[:, None])
        projected = project_l1_rows(torch.cat(pieces, -1))
        self.linear[0].copy_(projected[:, :self.width][self.row, self.col])
        self.linear[1].copy_(projected[:, self.width:2*self.width][self.row, self.col])
        if self.rank:
            self.mix.copy_(projected[:, 2*self.width:2*self.width+self.rank])
            pdense = project_l1_rows(self._dense_products(self.width))
            self.products.copy_(pdense[:, :, self.row, self.col])
        self.bias.copy_(projected[:, -1])
        if record:
            return float(sum((p-old).square().sum() for p, old in zip(self.parameters(), before)).sqrt())
        return None

    @torch.no_grad()
    def norm_report(self):
        dense = self._dense_linear(self.width)
        row_sum = dense.abs().sum((0, 2)) + self.bias.abs()
        if self.rank:
            row_sum = row_sum + self.mix.abs().sum(-1)
            product_max = float(self._dense_products(self.width).abs().sum(-1).max())
        else:
            product_max = 0.0
        return {"combined_row_l1_max": float(row_sum.max()), "product_row_l1_max": product_max,
                "parameter_count": sum(p.numel() for p in self.parameters())}


class MatryoshkaEncoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.width, self.ports, self.eta = config.width, config.ports, config.eta
        if (self.width, self.ports) != (64, 16):
            raise ValueError("Approved architecture uses16 ports of width64")
        torch.manual_seed(config.seed)
        self.recursive = config.condition != "direct"
        # Choose direct width BEFORE outcomes by closest parameter count to the
        # shared encoder, holding its two-hidden-layer architecture unchanged.
        hidden = config.reader_hidden
        if not self.recursive:
            reference = config.input_dim*hidden + hidden + hidden*hidden+hidden + hidden*1024+1024 + 38016
            candidates = range(64, 2049)
            hidden = min(candidates, key=lambda h: (abs(config.input_dim*h+h+h*h+h+h*64+64-reference), h))
        out = self.ports*self.width if self.recursive else self.width
        self.reader = nn.Sequential(nn.Linear(config.input_dim, hidden), nn.GELU(),
                                    nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, out), nn.Tanh())
        # Explicit torch Linear default initializers are part of the manifest.
        if self.recursive:
            if config.condition == "untied_width":
                ranks = [8]*4
            elif config.condition == "untied_params":
                ranks = [2, 1, 1, 1]
            elif config.condition == "additive":
                ranks = [0]
            else:
                ranks = [8]
            self.cells = nn.ModuleList([TriangularCell(self.width, r) for r in ranks])
        else:
            self.cells = nn.ModuleList()
        self.head = nn.Linear(self.width, config.input_dim)
        self.project_()

    @staticmethod
    def merge_level(node: int):
        if not 1 <= node < 16:
            raise ValueError("Only nodes1..15 are merges")
        return 3 - (node.bit_length() - 1)

    def cell_for_node(self, node: int):
        if not self.recursive:
            raise ValueError("Direct baseline has no native composition interface")
        return self.cells[0 if len(self.cells) == 1 else self.merge_level(node)]

    def _eta(self, eta):
        return self.eta if eta is None else float(eta)

    def base(self, x: Tensor, width=64, *, noise=None, noise_seed=None, eta=None, detach=False):
        if not self.recursive:
            raise ValueError("Direct baseline has no base-code ports")
        eta = self._eta(eta)
        clean = self.reader(x).reshape(-1, self.ports, self.width)[..., :width]
        if detach:
            clean = clean.detach()
        if noise is None:
            noise = noise_bank(len(x), width, seed=noise_seed, device=x.device, dtype=x.dtype, eta=eta)[:, 16:]
        elif noise.shape[-2] == 32:
            noise = noise[:, 16:, :width]
        return (clean + noise[..., :width]) / (1 + eta)

    def compose(self, u: Tensor, v: Tensor, node=1, *, noise=None, noise_seed=None,
                noise_key=0, eta=None, mode="full", anchors=None, prepared=None):
        eta = self._eta(eta)
        cell = self.cell_for_node(node)
        if self.config.condition == "one_child":
            v = torch.zeros_like(v)
        if mode == "anchored":
            if anchors is None:
                raise ValueError("Anchored ablation requires source-only mean codes")
            u0, v0 = anchors
            u0, v0 = torch.broadcast_to(u0, u.shape), torch.broadcast_to(v0, v.shape)
            if self.config.condition == "one_child":
                v0 = torch.zeros_like(v0)
            raw = cell(u, v0, prepared=prepared) + cell(u0, v, prepared=prepared) - cell(u0, v0, prepared=prepared)
        else:
            raw = cell(u, v, mode=mode, prepared=prepared)
        if noise is None:
            if noise_seed is None:
                noise = (torch.rand_like(raw)*2-1)*eta
            else:
                generator = torch.Generator().manual_seed((int(noise_seed)+1000003*int(noise_key)) % (2**63-1))
                shape = (*raw.shape[:-1], self.width)
                noise = ((torch.rand(shape, generator=generator, dtype=raw.dtype)[..., :raw.shape[-1]]*2-1)*eta).to(raw.device)
        return (raw + noise) / (1 + eta)

    def encode_from_base(self, base: Tensor, *, noise=None, noise_seed=None, eta=None,
                         return_nodes=False, mode="full", detach_root=False):
        eta = self._eta(eta)
        width = base.shape[-1]
        if base.shape[1] != 16:
            raise ValueError("Expected16 actual base ports")
        if noise is None:
            noise = noise_bank(len(base), width, seed=noise_seed, device=base.device, dtype=base.dtype, eta=eta)
        prepared = [cell.prepare(width) for cell in self.cells]
        nodes = {16+i: base[:, i] for i in range(16)}
        current = base
        for level, start in enumerate((8, 4, 2, 1)):
            u, v = current[:, ::2], current[:, 1::2]
            cell_index = 0 if len(self.cells) == 1 else level
            current = self.compose(u, v, node=start, noise=noise[:, start:2*start, :width],
                                   eta=eta, mode=mode, prepared=prepared[cell_index])
            nodes.update({start+i: current[:, i] for i in range(start)})
        if detach_root:
            nodes[1] = nodes[1].detach()
        return nodes if return_nodes else nodes[1]

    def encode(self, x: Tensor, width=64, *, noise=None, noise_seed=None, eta=None,
               return_nodes=False, detach_base=False, detach_root=False, mode="full"):
        eta = self._eta(eta)
        if noise is None:
            noise = noise_bank(len(x), width, seed=noise_seed, device=x.device, dtype=x.dtype, eta=eta)
        if not self.recursive:
            z = (self.reader(x)[..., :width] + noise[:, 1, :width]) / (1 + eta)
            if detach_root:
                z = z.detach()
            return {1:z} if return_nodes else z
        base = self.base(x, width, noise=noise, eta=eta, detach=detach_base)
        return self.encode_from_base(base, noise=noise, eta=eta, return_nodes=return_nodes,
                                     mode=mode, detach_root=detach_root)

    def predictions(self, root: Tensor, widths=(8, 16, 32, 64)):
        return {m: F.linear(root[:, :m].contiguous(), self.head.weight[:, :m].contiguous(), self.head.bias) for m in widths}

    def loss(self, x: Tensor, objective="nested", *, widths=None, **encode_kwargs):
        widths = tuple(widths) if widths is not None else ((64,) if objective == "full" else (8,16,32,64))
        root = self.encode(x, width=max(widths), **encode_kwargs)
        values = {m:F.mse_loss(p, x) for m,p in self.predictions(root,widths).items()}
        return torch.stack(list(values.values())).mean(), values

    @torch.no_grad()
    def project_(self, record=False):
        changes = [cell.project_(record=record) for cell in self.cells]
        old = self.head.weight.clone() if record else None
        self.head.weight.copy_(project_l1_rows(self.head.weight, 10.0))
        self.head.bias.clamp_(-5,5)
        if record:
            return {"cell_projection_l2":changes, "head_projection_l2":float((old-self.head.weight).norm())}
        return None

    @torch.no_grad()
    def norm_report(self):
        return {"cells":[cell.norm_report() for cell in self.cells],
                "head_row_l1_max":float(self.head.weight.abs().sum(-1).max()),
                "head_bias_abs_max":float(self.head.bias.abs().max()),
                "reader_hidden":self.reader[0].out_features,
                "parameter_count":sum(p.numel() for p in self.parameters())}

    def export_config(self):
        return asdict(self.config)


def make_model(input_dim: int, condition="nested", seed=0, device="cpu"):
    return MatryoshkaEncoder(ModelConfig(input_dim=int(input_dim), condition=condition, seed=int(seed))).to(device)


def load_model(checkpoint, device="cpu"):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = MatryoshkaEncoder(ModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["model"])
    return model.to(device), payload


def estimated_training_flops(model: MatryoshkaEncoder, batch=32, objective="nested"):
    """Frozen accounting: matmul multiply+add=2; backward=2 forward matmuls.

    Include pointwise cell/activation arithmetic and AdamW; exclude RNG, sort,
    gather/scatter/comparisons, memory transfers and reductions' scheduling.
    Projection comparison/sort costs are disclosed separately, not called FLOPs.
    """
    reader_forward = sum(2*batch*m.in_features*m.out_features for m in model.reader if isinstance(m,nn.Linear))
    cell_forward = 0
    if model.recursive:
        for nodes, level in ((8,0),(4,1),(2,2),(1,3)):
            rank=model.cells[0 if len(model.cells)==1 else level].rank
            # Dense zero-expanded kernels execute full64x64 products.
            cell_forward += nodes*batch*(4*64*64 + 4*64*rank*64 + 3*64*rank + 3*64)
    widths = (64,) if objective=="full" else (8,16,32,64)
    head_forward = 2*batch*model.config.input_dim*sum(widths)
    parameters=sum(p.numel() for p in model.parameters())
    reader_pointwise = batch*(16*model.reader[0].out_features+8*model.reader[4].out_features)
    total=3*(reader_forward+cell_forward+head_forward+reader_pointwise)+16*parameters
    return {"estimated_flops_per_step":int(total),"reader_forward":int(reader_forward),
            "cell_forward":int(cell_forward),"head_forward":int(head_forward),
            "optimizer_estimate":16*parameters,
            "uncounted":"RNG; sorting/comparisons; gather/scatter; memory movement; runtime scheduling"}
