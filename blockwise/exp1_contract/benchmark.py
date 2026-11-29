"""Run python -m blockwise.exp1_contract.benchmark on one CUDA GPU."""

from statistics import median
from time import perf_counter

import torch

from blockwise.exp1_contract.data import LaplaceTask
from blockwise.shared.config import Config
from common.sigreg import sigreg


def loop_sigreg(z):
    return torch.stack([sigreg(block, 16) for block in z.split(8, dim=-1)]).mean()


def benchmark():
    cfg = Config("laplace", dim=128, seed=0)
    methods = {"full": lambda z: sigreg(z, 256),
               "loop": loop_sigreg,
               "batched": lambda z: sigreg(z, 16, block_size=8)}
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    for scope in ("regularizer", "training_step"):
        steps = {}
        for name, regularize in methods.items():
            torch.manual_seed(cfg.seed)
            task = LaplaceTask(cfg)
            encoder = task.encoder.cuda()
            opt = torch.optim.Adam(encoder.parameters(), lr=cfg.lr)
            batches = task.batches()
            z = torch.randn(2, cfg.batch_size, cfg.dim, device="cuda", requires_grad=True)

            def regularizer_step(fn=regularize, inputs=z):
                inputs.grad = None
                fn(inputs).backward()

            def training_step(fn=regularize, model=encoder, optimizer=opt, data=batches):
                views = next(data)
                optimizer.zero_grad(set_to_none=True)
                emb = torch.stack([model(view.cuda()) for view in views])
                alignment = (emb - emb.mean(dim=0, keepdim=True)).square().mean()
                (alignment + cfg.weight * fn(emb)).backward()
                optimizer.step()

            steps[name] = regularizer_step if scope == "regularizer" else training_step

        timings = {name: [] for name in steps}
        order = list(steps)
        for round_id in range(10):
            for name in order:
                torch.cuda.synchronize()
                start = perf_counter()
                for _ in range(25):
                    steps[name]()
                    torch.cuda.synchronize()
                ms = (perf_counter() - start) * 1000 / 25
                if round_id:
                    timings[name].append(ms)
            order = order[1:] + order[:1]
        for name, times in timings.items():
            print(f"{scope:14} {name:7} median={median(times):.3f} ms "
                  f"range=[{min(times):.3f}, {max(times):.3f}]", flush=True)


if __name__ == "__main__":
    benchmark()
