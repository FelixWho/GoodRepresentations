"""An invertible observation map with no nonzero affine latent readout."""
import numpy as np
from .common import haar, seed
from .data import World


class NonlinearWorld(World):
    def __init__(self, spec):
        super().__init__(spec)
        rng = np.random.default_rng(seed('nonlinear_renderer', spec['name']))
        self.rotations = [haar(self.d, rng) for _ in range(3)]
        self.alpha = spec['warp_strength']

    def warp(self, x):
        a = self.alpha
        return (x + a*x**3) / np.sqrt(1 + 6*a + 15*a*a)

    def observe(self, z):
        a, b, c = self.rotations
        block = self.warp(self.warp(z @ a) @ b) @ c
        return np.column_stack((block, self.anchor(z)))

    def metadata(self):
        return dict(super().metadata(), rotations=self.rotations,
                    observation='two dense cubic layers plus a designated cubic anchor')
