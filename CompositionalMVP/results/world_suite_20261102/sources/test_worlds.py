"""Physics/split checks independent of the learned predictor."""
import unittest
import numpy as np
from worlds import WORLDS, Sensor


class WorldsTest(unittest.TestCase):
    def test_splits_all_worlds(self):
        rng = np.random.default_rng(1)
        for world in WORLDS.values():
            for split in ("train", "val", "id", "ood"):
                s = world.sample(rng, 256, split)
                a, b = world.split_axes
                held = (s[:, a] > 0) & (s[:, b] > 0)
                self.assertTrue(np.all(held) if split == "ood" else not np.any(held))

    def test_sensor_has_invertible_state_information(self):
        rng = np.random.default_rng(2)
        for dim in (3, 4):
            s = rng.normal(size=(256, dim))
            for kind in ("cross", "fourier"):
                sensor = Sensor(dim, kind, rng)
                np.testing.assert_allclose(sensor.decode_state(sensor(s)), s, atol=1e-13)

    def test_integration_accuracy_and_rollout_finiteness(self):
        rng = np.random.default_rng(3)
        for world in WORLDS.values():
            s = world.sample(rng, 128, "ood")
            a = world.step(s)
            b = world.step(s, max_internal_step=.005)
            np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4, err_msg=world.name)
            for _ in range(20):
                s = world.step(s)
            self.assertTrue(np.isfinite(s).all(), world.name)
            if world.name == "food_chain":
                self.assertTrue(np.all(2+.9*s > 0))

    def test_linear_exact_solution(self):
        world = WORLDS["linear"]
        s = np.array([[.4, -.2, .7]])
        angle = 2.5*world.dt
        expected = np.array([[(.4*np.cos(angle)+.2*np.sin(angle))*np.exp(-.1*world.dt),
                              (.4*np.sin(angle)-.2*np.cos(angle))*np.exp(-.1*world.dt),
                              .7*np.exp(-.3*world.dt)]])
        np.testing.assert_allclose(world.step(s), expected, atol=1e-8)

    def test_collision_exchanges_velocities(self):
        w = WORLDS["collisions"]
        s = np.array([[-.1/.85, .5, .1/.85, -.5]])
        final = w.step(s, dt=.1)
        np.testing.assert_allclose(final[:, [1, 3]], [[-.5, .5]], atol=1e-12)
        np.testing.assert_allclose(final[:, [0, 2]]*.85, [[-.1, .1]], atol=1e-12)

    def test_collision_energy_and_geometry(self):
        w, rng = WORLDS["collisions"], np.random.default_rng(4)
        s = w.sample(rng, 1024, "id")
        energy = np.sum(s[:, [1, 3]]**2, axis=1)
        for _ in range(20):
            s = w.step(s)
            np.testing.assert_allclose(np.sum(s[:, [1, 3]]**2, axis=1), energy, atol=1e-12)
            q = s[:, [0, 2]]*.85
            self.assertTrue(np.all(np.abs(q) <= .95+1e-10))
            self.assertTrue(np.all(q[:, 1]-q[:, 0] >= .1-1e-10))


if __name__ == "__main__":
    unittest.main()
