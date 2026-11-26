"""Signal validity, gradient calibration, and no-label candidate selection."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.weight_sweep import ControlWorld,calibrated_weights,signal_screen,eligible,settings,initial_model,gradient_ratios
from src.campaign_world import random


class WeightSweepContracts(unittest.TestCase):
    def test_controls_have_required_footprints_and_same_singular_values(self):
        sparse=ControlWorld(0,'sparse');dense=ControlWorld(0,'dense');z=random(0,'control_contract').normal(size=(24,5))
        for i in range(5):
            changed=z.copy();changed[:,i]+=.1
            difference=sparse.observe(changed)-sparse.observe(z)
            self.assertEqual(np.count_nonzero(np.max(abs(difference),axis=0)>1e-10),2)
            difference=dense.observe(changed)-dense.observe(z)
            self.assertEqual(np.count_nonzero(np.max(abs(difference),axis=0)>1e-10),10)
        np.testing.assert_allclose(np.linalg.svd(sparse.mixing,compute_uv=False),np.linalg.svd(dense.mixing,compute_uv=False))
        np.testing.assert_array_equal(sparse.sample(24,'fit')[1],dense.sample(24,'fit')[1])

    def test_grid_keeps_raw_weights_and_expands_only_with_unlabeled_gradients(self):
        s,_=settings();regular=[{'median_ratio':{'D':1.,'E':1.}}]*3
        p=calibrated_weights(regular,s)
        self.assertEqual(p['D']['weights'],[.01,.1,1.,10.,100.])
        changed=[{'median_ratio':{'D':1e-5,'E':1e5}}]*3;p=calibrated_weights(changed,s)
        for m in ['D','E']:
            self.assertTrue(set(s['weights'][1:]).issubset(p[m]['weights']))
            ratio=p[m]['ratio'];self.assertLessEqual(min(p[m]['weights'])*ratio,.10001);self.assertGreaterEqual(max(p[m]['weights'])*ratio,9.999)

    def test_signal_screen_rejects_annihilation_and_accepts_strong_cubics(self):
        z=random(2,'signal_contract').normal(size=(8192,5));x=z**3-3*z
        signal=signal_screen(z,x,2,8)
        self.assertTrue(signal['noise_pass'])
        null=signal_screen(z,np.zeros_like(x),2,8)
        self.assertFalse(null['noise_pass'])
        self.assertEqual(null['reproducible_strength'],0.)

    def test_candidate_gate_rejects_low_loss_without_signal(self):
        s,_=settings();view=dict(rank=5,eigenvalues=[1.]*5,covariance_rmse=.01,gaussian_cf_unbiased=.0001)
        baseline=dict(higher_loss=1.,dsreg_loss=1.,observation_reconstruction_mse=1.)
        a=dict(population=dict(views=[view,view]),higher_loss=.1,dsreg_loss=.1,observation_reconstruction_mse=1.,signal_valid=False)
        self.assertIn('identifying_signal',eligible(a,baseline,'E',s)['reasons'])
        self.assertTrue(eligible(a,baseline,'D',s)['eligible'])
        a['signal_valid']=True;self.assertTrue(eligible(a,baseline,'E',s)['eligible'])
        a['observation_reconstruction_mse']=2;self.assertFalse(eligible(a,baseline,'E',s)['eligible'])

    def test_common_checkpoint_gradient_calibration_does_not_update_encoder(self):
        s,c=settings();s=copy.deepcopy(s);c=copy.deepcopy(c)
        s['gradient_batches']=2;c['encoder_pool']=128;c['encoder_batch']=64
        w=ControlWorld(1,'sparse');m,_=initial_model(w,c,1);before={k:v.clone() for k,v in m.state_dict().items()}
        result=gradient_ratios(m,w,'sparse_control',np.ones(5)*.01,c,s,1,'cpu')
        for key,value in m.state_dict().items():torch.testing.assert_close(value,before[key])
        for value in result['median_ratio'].values():self.assertTrue(np.isfinite(value));self.assertGreater(value,0)


if __name__=='__main__':unittest.main()
