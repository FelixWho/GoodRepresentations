"""Five-factor extension with independent, recorded SHA-256 random streams."""
import hashlib
import numpy as np
from .common import haar
from .nonlinear_world import NonlinearWorld


def stream(namespace, name, index):
    return int.from_bytes(hashlib.sha256(f'{namespace}/{name}/{index}'.encode()).digest()[:8], 'big')


class OrderWorld(NonlinearWorld):
    def __init__(self, spec, namespace, index):
        super().__init__(spec)
        if self.d != 5:
            raise ValueError('Order experiment requires five learned coordinates')
        self.namespace, self.index = namespace, index
        rng = np.random.default_rng(stream('order_front_v1', 'renderer', 0))
        self.rotations = [haar(5, rng) for _ in range(3)]

    def evaluation_pairs(self, n, split, rep=0):
        rng = np.random.default_rng(stream(self.namespace, split, self.index))
        shared = rng.normal(size=(n, 5))
        z = np.sqrt(self.rho)*shared[None]+np.sqrt(1-self.rho)*rng.normal(size=(2, n, 5))
        return np.stack([self.observe(v) for v in z]), z, shared

    def reference(self, n, split):
        return np.random.default_rng(stream(self.namespace, split, self.index)).normal(size=(n, 5))

    def parity(self, n, split, sign):
        rng = np.random.default_rng(stream(self.namespace, split, self.index))
        selected, count = [], 0
        while count<n:
            z = rng.normal(size=(max(1024, 2*(n-count)), 5))
            z = z[np.prod(np.sign(z), axis=1)==sign]
            selected.append(z)
            count += len(z)
        return np.concatenate(selected)[:n]

    def metadata(self):
        return dict(super().metadata(), namespace=self.namespace, index=self.index,
                    renderer_seed=stream('order_front_v1', 'renderer', 0),
                    seed_scheme='SHA256(namespace/stream/index), first eight bytes unsigned big-endian')
