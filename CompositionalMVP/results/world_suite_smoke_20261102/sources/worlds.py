"""Seven small systems, defined in normalized coordinates.

ODE systems use RK4 with internal steps <=0.01. Collisions use exact event
times for equal masses in a box. All transitions cover 0.15 time units.
"""
from dataclasses import dataclass
import itertools
import numpy as np


@dataclass(frozen=True)
class World:
    name: str
    title: str
    dim: int
    split_axes: tuple[int, int]
    family: str
    dt: float = .15

    def rhs(self, s):
        if self.name == "linear":
            x, y, z = s.T
            return np.column_stack([-2.5*y-.1*x, 2.5*x-.1*y, -.3*z])
        if self.name == "lorenz":
            p = 12*s + [0, 0, 25]
            x, y, z = p.T
            return np.column_stack([10*(y-x), x*(28-z)-y, x*y-(8/3)*z])/12
        if self.name == "food_chain":
            x, y, z = (2+.9*s).T
            return np.column_stack([x*(1-.6*y), y*(-.7+.4*x-.3*z),
                                    z*(-.5+.25*y)])/.9
        if self.name in ("springs", "cubic_springs"):
            q1, v1, q2, v2 = s.T
            a1 = -1.2*q1-.7*(q1-q2)-.1*v1
            a2 = -.8*q2-.7*(q2-q1)-.1*v2
            if self.name == "cubic_springs":
                a1 = a1 - 2*q1**3
                a2 = a2 - 2*q2**3
            return np.column_stack([v1, a1, v2, a2])
        if self.name == "pendulums":
            theta1, omega1, theta2, omega2 = (s * [1.8, 2., 1.8, 2.]).T
            a1 = -9.81*np.sin(theta1)-.1*omega1+.5*np.sin(theta2-theta1)
            a2 = -9.81*np.sin(theta2)-.1*omega2+.5*np.sin(theta1-theta2)
            return np.column_stack([omega1, a1, omega2, a2])/[1.8, 2., 1.8, 2.]
        raise ValueError(f"No smooth rhs for {self.name}")

    def step(self, s, dt=None, max_internal_step=.01):
        dt = self.dt if dt is None else dt
        if self.name == "collisions":
            return collision_step(s, dt)
        p = np.asarray(s, dtype=np.float64).copy()
        n = max(1, int(np.ceil(dt/max_internal_step)))
        h = dt/n
        for _ in range(n):
            a = self.rhs(p)
            b = self.rhs(p+h*a/2)
            c = self.rhs(p+h*b/2)
            d = self.rhs(p+h*c)
            p += h*(a+2*b+2*c+d)/6
        if not np.isfinite(p).all():
            raise FloatingPointError(f"Nonfinite {self.name} state")
        return p

    def sample(self, rng, n, split):
        pieces, count = [], 0
        while count < n:
            s = rng.uniform(-1, 1, (max(256, 3*n), self.dim))
            if self.name == "collisions":
                # Identifiable left/right particles; radius .05, centers .85*s.
                s = s[.85*(s[:, 2]-s[:, 0]) > .12]
            a, b = self.split_axes
            heldout = (s[:, a] > 0) & (s[:, b] > 0)
            s = s[heldout if split == "ood" else ~heldout]
            pieces.append(s)
            count += len(s)
        return np.concatenate(pieces)[:n]


def collision_step(s, dt):
    p = np.asarray(s, dtype=np.float64) * [.85, 2., .85, 2.]
    q1, v1, q2, v2 = p.T.copy()
    remaining = np.full(len(s), dt)
    eps = 1e-11
    for _ in range(32):
        def wall(q, v):
            t = np.full(len(q), np.inf)
            positive, negative = v > eps, v < -eps
            t[positive] = (.95-q[positive])/v[positive]
            t[negative] = (-.95-q[negative])/v[negative]
            return np.maximum(t, 0)
        t1, t2 = wall(q1, v1), wall(q2, v2)
        tc = np.full(len(s), np.inf)
        closing = v1-v2 > eps
        tc[closing] = np.maximum(0., (q2[closing]-q1[closing]-.1)/(v1[closing]-v2[closing]))
        t = np.minimum.reduce([remaining, t1, t2, tc])
        q1 += v1*t
        q2 += v2*t
        active = remaining > eps
        hit_c = active & (tc <= t+eps)
        hit1, hit2 = active & (t1 <= t+eps), active & (t2 <= t+eps)
        old1 = v1.copy()
        v1[hit_c] = v2[hit_c]
        v2[hit_c] = old1[hit_c]
        v1[hit1] *= -1
        v2[hit2] *= -1
        remaining -= t
        if np.max(remaining) <= eps:
            break
    else:
        raise RuntimeError("Collision event budget exceeded")
    return np.column_stack([q1, v1, q2, v2])/[.85, 2., .85, 2.]


WORLDS = {w.name: w for w in [
    World("linear", "Linear rotation", 3, (0, 1), "linear control"),
    World("springs", "Coupled springs", 4, (0, 2), "linear physical interaction"),
    World("food_chain", "Three-species food chain", 3, (0, 1), "cross-variable nonlinearities"),
    World("cubic_springs", "Cubic springs", 4, (0, 2), "self and cross effects"),
    World("pendulums", "Coupled pendulums", 4, (0, 2), "non-polynomial periodic forces"),
    World("collisions", "Elastic collisions", 4, (1, 3), "discontinuous contact events"),
    World("lorenz", "Lorenz dynamics", 3, (0, 1), "chaotic nonlinear dynamics"),
]}


class Sensor:
    def __init__(self, dim, kind, rng):
        self.state_dim, self.kind = dim, kind
        self.pairs = list(itertools.combinations(range(dim), 2))
        self.output_dim = dim + len(self.pairs) if kind == "cross" else 12
        self.rotation, _ = np.linalg.qr(rng.normal(size=(self.output_dim, self.output_dim)))
        self.frequency = rng.normal(scale=1.75, size=(dim, self.output_dim-dim))
        self.phase = rng.uniform(-np.pi, np.pi, self.output_dim-dim)

    def __call__(self, s):
        if self.kind == "cross":
            raw = np.column_stack([s] + [s[:, i]*s[:, j] for i, j in self.pairs])
        else:
            raw = np.column_stack([s, np.sin(s@self.frequency+self.phase)])
        return raw@self.rotation

    def decode_state(self, readings):
        return (readings@self.rotation.T)[:, :self.state_dim]
