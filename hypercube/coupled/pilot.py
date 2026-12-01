"""Training-only calibration and validation of one paired RBF field per domain."""

import argparse
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from hypercube.coupled.core import ROOT, diffusion, factorize, kernel, train_step, write_json
from hypercube.coupled.shapes import TRAINING_PAIR
from hypercube.exp3_continuous.data import INPUTS, load_mixing, sample_views
from hypercube.exp3_continuous.objective import regularizer
from hypercube.shared.model import encoder, observations


def setup(domain, device, data):
    rng = torch.Generator().manual_seed(1701)
    if domain == "binary":
        _, clean, noise = observations("easy", 17)

        def batch():
            x = clean[torch.randint(16, (128,), generator=rng)]
            return (x + noise * torch.randn(2, 128, 32, generator=rng)).to(device)

    elif domain == "continuous":
        mixing = load_mixing(0, data or INPUTS)

        def batch():
            return sample_views(mixing, 128, rng)[1].to(device)

    else:
        from blockwise.exp2_cifar.data import ImageEncoder
        from hypercube.coupled.images import batch_stream, image_forward

        if data is None:
            raise ValueError("Image pilot needs --data")
        batches = batch_stream(domain, data, 17, 31, 128, 0)
        dim = 128 if domain == "cifar10" else 6
        return ImageEncoder(dim).to(device), lambda: next(batches).to(device), image_forward, 0.001
    return encoder(4).to(device), batch, lambda model, x: model(x), 0.003


def rms(x):
    return x.square().mean().sqrt().item()


def trial(domain, method, device, data):
    torch.manual_seed(17)
    model, batch, forward, lr = setup(domain, device, data)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    proj = torch.Generator(device=device).manual_seed(1710)

    def base(z):
        return (z[0] - z[1]).square().sum(-1).mean(), regularizer(z, method, proj)

    def clock():
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        return perf_counter()

    for step in range(1, 31):
        z = forward(model, batch())
        train_step(sum(base(z)), model, opt, step)
    x = batch()
    with torch.no_grad():
        z = forward(model, x)
    z.requires_grad_(True)
    align, reg = base(z)
    ga = torch.autograd.grad(align, z, retain_graph=True)[0]
    gr = torch.autograd.grad(reg, z)[0]
    n = z.size(1)
    h = torch.pdist(z.detach().mean(0).double()).median().item()
    sigma = 0.1 * 2 * n * rms(ga + gr)
    if min(h, sigma) <= 0:
        raise ValueError("Degenerate pilot anchors or gradients")
    settings = dict(h=h, sigma=sigma)
    k = kernel(z, h)
    root = factorize(k)
    field_rng = torch.Generator(device=device).manual_seed(1702)
    samples = root @ torch.randn(n, 8192, generator=field_rng, dtype=root.dtype, device=device)
    err = ((torch.cov(samples) - k).norm() / k.norm()).item()
    offdiag = k[~torch.eye(n, dtype=torch.bool, device=device)]
    diagnostics = dict(
        covariance_relative_error=err,
        field_mean_rms=rms(samples.mean(1)),
        offdiag_mean=offdiag.mean().item(),
        offdiag_sd=offdiag.std().item(),
        common_translation_variance_fraction=k.mean().item(),
        alignment_gradient_rms=rms(ga),
        regularizer_gradient_rms=rms(gr),
        h=h,
        sigma=sigma,
        alignment_before=align.item(),
        dim=z.size(-1),
    )
    for mode in ("baseline", "coupled", "independent"):
        net, optimizer = deepcopy((model, opt))
        rng = torch.Generator(device=device).manual_seed(1703)
        if mode != "baseline":
            extra = diffusion(z, **settings, rng=rng, independent=mode == "independent")
            g = torch.autograd.grad(extra, z)[0]
            diagnostics[mode + "_gradient_rms"] = rms(g)
            diagnostics[mode + "_view_gradient_max_difference"] = (g[0] - g[1]).abs().max().item()
        times = []
        rng.manual_seed(1703)
        for rep in range(5):
            start = clock()
            zz = forward(net, x)
            loss = sum(base(zz))
            if mode != "baseline":
                loss = loss + diffusion(zz, **settings, rng=rng, independent=mode == "independent")
            train_step(loss, net, optimizer, rep + 31)
            times.append(1000 * (clock() - start))
            if rep == 0:
                with torch.no_grad():
                    after = forward(net, x)
                    diagnostics[mode + "_alignment_after"] = (
                        (after[0] - after[1]).square().sum(-1).mean().item()
                    )
        diagnostics[mode + "_step_ms"] = median(times)
    start = clock()
    for _ in range(30):
        factorize(kernel(z, h))
    diagnostics["kernel_factorization_ms"] = (clock() - start) * 1000 / 30
    return settings, diagnostics


def run(domain, device, data, output):
    settings, diagnostics = {}, {}
    methods = ("moments",) if domain == "binary" else ("moments", "uniform_moments")
    for method in methods:
        settings[method], diagnostics[method] = trial(domain, method, device, data)
    passed = all(
        d["covariance_relative_error"] < 0.08
        and d["field_mean_rms"] < 0.05
        and d["coupled_view_gradient_max_difference"] == 0
        and 0.05 < d["offdiag_mean"] < 0.95
        for d in diagnostics.values()
    )
    write_json(
        output,
        dict(
            protocol="paired-rbf-v1",
            domain=domain,
            device=device,
            seed=17,
            settings=settings,
            diagnostics=diagnostics,
            checks_passed=passed,
            **({"training_pair": TRAINING_PAIR} if domain.startswith("shapes-") else {}),
        ),
    )
    print(output, "mechanism checks passed:", passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=("binary", "continuous", "cifar10", "shapes-A", "shapes-B"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--data", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a.domain, a.device, a.data, a.output or ROOT / ("pilot-" + a.domain + ".json"))
