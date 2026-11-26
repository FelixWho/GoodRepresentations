"""Observation support, evidence controls, and supervised diagnostic separation."""
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.common import ROOT, read_json
from src.campaign_world import random
from src.reusable import PAIRS
from src.reuse_confirmation import ConfirmationWorld, percentile_transform, oracle_maps


class ConfirmationContracts(unittest.TestCase):
    def setUp(self):
        self.cfg = read_json(ROOT/'configs/reuse_confirmation.json')

    def test_no_absent_pair_effect_for_every_family_and_control(self):
        z = random(8,'support').normal(size=(16,5))
        for seed in range(2000,2004):
            for condition in ['shared','unrelated','weak','isolated','disconnected','strong']:
                world = ConfirmationWorld(seed,self.cfg,condition)
                self.assertFalse(np.any(world.observed & world.reserved_unseen))
                for k in np.flatnonzero(~world.observed):
                    i,j = PAIRS[k]
                    a,b = np.eye(5)[i]*.01,np.eye(5)[j]*.01
                    effect = world.observe(z+a+b)-world.observe(z+a-b)-world.observe(z-a+b)+world.observe(z-a-b)
                    np.testing.assert_allclose(effect,0,atol=5e-14)

    def test_unseen_functions_do_not_enter_negative_control_observations(self):
        world = ConfirmationWorld(2003,self.cfg,'unrelated')
        z = random(8,'negative').normal(size=(32,5))
        before = world.observe(z)
        for k in np.flatnonzero(~world.observed):
            world.weights[5+2*k:7+2*k] *= 20
        np.testing.assert_array_equal(before,world.observe(z))

    def test_evidence_and_paired_worlds(self):
        worlds = {c:ConfirmationWorld(2000,self.cfg,c) for c in ['shared','weak','isolated','disconnected','strong']}
        def evidence(world):
            energy = world.strength**2*world.coefficients**2*world.observed
            return np.array([sum(energy[k] for k,pair in enumerate(PAIRS) if i in pair) for i in range(5)])
        self.assertTrue(np.all(evidence(worlds['disconnected'])>0))
        self.assertEqual(evidence(worlds['isolated'])[0],0)
        self.assertAlmostEqual(evidence(worlds['weak'])[0]/evidence(worlds['shared'])[0],.04)
        np.testing.assert_allclose(evidence(worlds['strong']),4*evidence(worlds['shared']))
        for world in worlds.values():
            np.testing.assert_array_equal(world.sample(32,'test')[1],worlds['shared'].sample(32,'test')[1])
            np.testing.assert_array_equal(world.weights,worlds['shared'].weights)

    def test_percentiles_are_finite_monotone_and_frozen(self):
        reference = random(4,'percentiles').normal(size=(128,5))
        transform = percentile_transform(reference)
        q = transform(np.repeat(np.linspace(-20,20,100)[:,None],5,axis=1))
        self.assertTrue(np.isfinite(q).all())
        self.assertTrue(np.all(np.diff(q,axis=0)>=0))

    def test_oracle_rotation_recovers_rotated_factors_on_disjoint_samples(self):
        calls = []
        class World:
            def sample(self,n,name):
                calls.append(name)
                z = random(3,name).normal(size=(n,5))
                return np.stack([z,z]),np.stack([z,z])
        model = torch.nn.Linear(5,5,bias=False)
        q = np.linalg.qr(random(7,'rotation').normal(size=(5,5)))[0]
        with torch.no_grad():
            model.weight.copy_(torch.tensor(q.T,dtype=torch.float32))
        cfg = dict(fit_n=512,validation_n=128,steps=2,width=8)
        with tempfile.TemporaryDirectory() as tmp:
            rotation,decoder = oracle_maps(Path(tmp),model,lambda a:a,World(),cfg,3,'cpu')
            np.testing.assert_allclose(q@rotation,np.eye(5),atol=1e-6)
            self.assertTrue(read_json(Path(tmp)/'diagnosis.json')['supervised'])
        self.assertEqual(calls,['oracle_map_fit_n','oracle_map_validation_n'])


if __name__=='__main__':
    unittest.main()
