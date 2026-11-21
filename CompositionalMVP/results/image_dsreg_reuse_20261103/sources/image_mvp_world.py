"""Private simulator/data writer. Learners receive whole images and outcomes only.

Factor arrays, image-formation coefficients, and generating task programs are
written to a separate grading file, never returned through the learner API.
"""
from pathlib import Path
import json
import numpy as np


class HiddenImageWorld:
    def __init__(self, seed=731, side=24):
        self.side = side
        self._dimension = 4
        rng = np.random.default_rng(seed)
        yy, xx = np.meshgrid(np.linspace(-1, 1, side), np.linspace(-1, 1, side), indexing="ij")
        def compact(t):
            return np.where(t > 0, np.exp(-.12/np.maximum(t, 1e-12)), 0.)
        masks = [np.ones_like(xx),
                 compact(1-((xx+.25)/.95)**2-((yy+.15)/.9)**2),
                 compact(1-((xx-.3)/.8)**2-((yy-.1)/1.1)**2),
                 compact(1-((xx-.35*yy)/.68)**2)]
        self._masks = np.stack(masks, -1).reshape(-1, 4)
        a, b, c = [], [], []
        for i in range(4):
            phase = rng.uniform(-np.pi, np.pi)
            pattern = .7*np.sin((i+1.3)*np.pi*xx+.8*np.pi*yy+phase)+.5*np.cos(.7*np.pi*xx-(i+.8)*np.pi*yy)
            ai = self._masks[:, i]*(pattern.ravel()+rng.normal(scale=.15, size=side*side))
            ai *= .6*side/np.linalg.norm(ai)
            bi = self._masks[:, i]*rng.normal(size=side*side)
            bi *= .12*np.linalg.norm(ai)/np.linalg.norm(bi)
            ci = self._masks[:, i]*rng.normal(size=side*side)
            ci *= .08*np.linalg.norm(ai)/np.linalg.norm(ci)
            a.append(ai); b.append(bi); c.append(ci)
        self._a, self._b, self._c = [np.stack(v, 1) for v in (a, b, c)]
        self._background = (.12*np.sin(3*xx)*np.cos(2*yy)).ravel()

    def _sample(self, rng, n):
        return rng.normal(size=(n, self._dimension))

    def render(self, factors):
        r = (self._background+factors@self._a.T+np.tanh(factors)@self._b.T+
             np.sin(1.3*factors)@self._c.T)
        return (.5+.45*np.tanh(r/2)).astype(np.float32).reshape(-1, 1, self.side, self.side)

    def _outcome(self, s, kind, coordinates):
        a, b, c = s[:, coordinates].T
        if kind == "sum_product":
            return ((a*b+c)/np.sqrt(2))[:, None]
        if kind == "product_sum":
            return ((a+b)*c/np.sqrt(2))[:, None]
        if kind == "sum_sum":
            return ((a+b)/2+c/np.sqrt(2))[:, None]
        if kind == "product_product":
            return (a*b*c)[:, None]
        raise ValueError(kind)

    def write(self, output: Path, seed=20261103, npretrain=16384, ntest=2048):
        output.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        learner, grading = {}, {}
        rho = .9
        for split, n in (("train", npretrain), ("val", 2048), ("test", ntest), ("dsreg", 4096)):
            # The two visible views are OU successors of a hidden parent.
            parent = self._sample(rng, n)
            sa = rho*parent+np.sqrt(1-rho*rho)*self._sample(rng, n)
            sb = rho*parent+np.sqrt(1-rho*rho)*self._sample(rng, n)
            learner[f"{split}_a"], learner[f"{split}_b"] = self.render(sa), self.render(sb)
            grading[f"{split}_factors_a"], grading[f"{split}_factors_b"] = sa, sb
        source_specs = [("sum_product", (0, 1, 2)), ("product_sum", (0, 1, 2)),
                        ("sum_product", (0, 2, 3)), ("product_sum", (1, 2, 3)),
                        ("sum_product", (1, 3, 0)), ("product_sum", (3, 0, 2))]
        target_specs = [("sum_sum", (0, 1, 2)), ("product_product", (0, 1, 2)),
                        ("sum_sum", (1, 2, 3)), ("product_product", (1, 2, 3)),
                        ("sum_product", (0, 1, 3)), ("product_sum", (0, 1, 3))]
        for family, specs in (("source", source_specs), ("target", target_specs)):
            for index, (kind, coords) in enumerate(specs):
                for split, n in (("train", 1024), ("val", 512)) if family == "source" else (("evaluation", 1024),):
                    s = self._sample(rng, n)
                    key = f"{family}_{index:02d}_{split}"
                    learner[key+"_images"] = self.render(s)
                    learner[key+"_outcomes"] = self._outcome(s, kind, coords).astype(np.float32)
                    grading[key+"_factors"] = s
        np.savez_compressed(output/"observations.npz", **learner)
        np.savez_compressed(output/"grading_only.npz", **grading, a=self._a, b=self._b, c=self._c,
                            masks=self._masks, background=self._background)
        (output/"grading_only_programs.json").write_text(json.dumps(dict(source=source_specs, target=target_specs), indent=2))
        public = dict(image_shape=[1, self.side, self.side], rho=rho,
                      temporal_pair="two independent OU successors of an unobserved shared parent",
                      source_tasks=len(source_specs), target_tasks=len(target_specs),
                      supplied_to_learner="whole images, paired-image membership, scalar task outcomes, opaque task IDs",
                      withheld="factor values, factor count, renderer masks/coefficients, task formulas and variable bindings")
        (output/"data_manifest.json").write_text(json.dumps(public, indent=2))
        return public
