import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import haar
from src.nonlinear_world import NonlinearWorld
from src.observation_methods import fastica, fit_observation, transform_observation


class NonlinearContracts(unittest.TestCase):
    def world(self):
        return NonlinearWorld(dict(name='nonlinear_test', rho=[.9,.7,.4,.15],
                                   observation='two_layer_nonlinear', warp_strength=.2, anchor='cubic'))

    def test_ninth_degree_components_are_linearly_independent(self):
        w = self.world()
        a, b, c = w.rotations
        z = np.cbrt(b.T) @ a.T
        # These points make [(zA)^3 B]^3 C equal the full-rank matrix C.
        leading = (((z @ a)**3 @ b)**3) @ c
        np.testing.assert_allclose(leading, c, atol=1e-13)
        scale = np.sqrt(1+6*w.alpha+15*w.alpha**2)
        coefficient = w.alpha**4/scale**4
        actual = w.observe(1e4*z)[:, :-1]/1e36/coefficient
        np.testing.assert_allclose(actual, c, atol=2e-6)

    def test_warp_is_injective_and_not_an_affine_block(self):
        w = self.world()
        rng = np.random.default_rng(3)
        z = rng.normal(size=(1000, w.d))
        block = w.observe(z)[:, :-1]
        scale = np.sqrt(1+6*w.alpha+15*w.alpha**2)
        def inverse(values):
            target = values*scale
            x = np.cbrt(target/w.alpha)
            for _ in range(40):
                x -= (x+w.alpha*x**3-target)/(1+3*w.alpha*x*x)
            return x
        a, b, c = w.rotations
        recovered = inverse(inverse(block @ c.T) @ b.T) @ a.T
        np.testing.assert_allclose(recovered, z, atol=1e-12)
        np.testing.assert_array_equal(w.observe(z)[:, -1], w.anchor(z))
        self.assertGreater(np.linalg.norm(w.observe(2*z)[:, :-1]-2*block), 1.)

    def test_fastica_on_independent_nongaussian_sources(self):
        rng = np.random.default_rng(4)
        z = rng.laplace(size=(8000, 3))
        x = z @ haar(3, rng)
        mean, weight, info = fastica(x, rng)
        recovered = (x-mean) @ weight
        correlation = np.corrcoef(recovered.T, z.T)[:3, 3:]
        self.assertGreater(np.min(np.max(abs(correlation), axis=1)), .99)
        self.assertTrue(info['restarts'][info['selected_restart']]['converged'])

    def test_kernel_pca_matches_full_kernel_with_all_landmarks(self):
        from scipy.spatial.distance import cdist
        rng = np.random.default_rng(9)
        x = rng.normal(size=(80, 4))
        state, info = fit_observation(x, 3, 'kernel_1', 5, landmarks=len(x))
        code = transform_observation(x, state, 'kernel_1')
        normalized = (x-state['mean'])/state['std']
        kernel = np.exp(-info['gamma']*cdist(normalized, normalized, 'sqeuclidean'))
        center = np.eye(len(x))-np.ones((len(x),len(x)))/len(x)
        eig, vec = np.linalg.eigh(center @ kernel @ center)
        expected = (vec[:, -3:]*eig[-3:]) @ vec[:, -3:].T
        np.testing.assert_allclose(code @ code.T, expected, atol=1e-8)


if __name__ == '__main__':
    unittest.main()
