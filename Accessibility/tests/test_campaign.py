"""Controls that distinguish identifiability, leakage, scale and gradient failures."""
import sys
from pathlib import Path
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.campaign_world import ReuseWorld,random,distort
from src.campaign_losses import decoder_jacobians,whiten_tensor,moment_tensor,signal_spectrum,moment_penalty
from src.reusable import PAIRS,PairNet


class CampaignContracts(unittest.TestCase):
    def test_odd_unit_variance_functions_and_absent_edges(self):
        q,w=np.polynomial.hermite.hermgauss(128);q*=np.sqrt(2);w/=np.sqrt(np.pi)
        for family in ['tanh','erf','rational']:
            world=ReuseWorld(2,family);z=random(2,'edge_test').normal(size=(48,5))
            for k in range(25):
                f=world.scalar(q,k);np.testing.assert_allclose(f,-world.scalar(-q,k));self.assertAlmostEqual(w@(f*f),1.,places=10)
            for k in np.flatnonzero(~world.observed):
                i,j=PAIRS[k];h=1e-3;ei=np.eye(5)[i]*h;ej=np.eye(5)[j]*h
                delta=world.observe(z+ei+ej)-world.observe(z+ei-ej)-world.observe(z-ei+ej)+world.observe(z-ei-ej)
                np.testing.assert_allclose(delta,0,atol=2e-14)
            self.assertEqual(world.observed.sum(),5)

    def test_noiseless_injectivity_without_affine_block(self):
        world=ReuseWorld(3);z=random(3,'inverse').normal(size=(128,5))
        components=world.observe(z)@world.mixing
        u=components[:,:5]*np.sqrt(1+6*world.cubic+15*world.cubic**2)
        inverse=u.copy()
        for _ in range(30):inverse-=(inverse+world.cubic*inverse**3-u)/(1+3*world.cubic*inverse**2)
        np.testing.assert_allclose(inverse,z,atol=1e-12)
        self.assertTrue(np.all(world.cubic>0))
        # A linear combination has odd part sum b_i(z_i+c_i z_i^3).
        # Its cubic coefficients vanish only when all b_i vanish.
        self.assertEqual(np.linalg.matrix_rank(np.diag(world.cubic)),5)

    def test_invertible_gaussian_mixing(self):
        from scipy.special import ndtr
        z=random(1,'mix').normal(size=(20000,5));u=distort(z,'nonlinear_mixing',1.,1,'x')
        angle=2*np.pi*ndtr(u[:,0]);c,s=np.cos(angle),np.sin(angle)
        inverse=u.copy();inverse[:,1]=c*u[:,1]+s*u[:,2];inverse[:,2]=-s*u[:,1]+c*u[:,2]
        np.testing.assert_allclose(inverse,z,atol=2e-15)
        np.testing.assert_allclose(np.cov(u,rowvar=False),np.eye(5),atol=.04)

    def test_signal_annihilation_guard_and_rotation_invariance(self):
        t=torch.zeros(2,5,5,5,dtype=torch.float64)
        for k in range(5):t[:,k,k,k]=torch.tensor([1+k,2+k])
        floor=signal_spectrum(t)*.5;loss,_=moment_penalty(t,floor)
        zero=torch.zeros_like(t);bad,info=moment_penalty(zero,floor)
        self.assertEqual(float(loss),0);self.assertEqual(float(bad),2)
        self.assertEqual(float(info['ratio']),0) # the unguarded loophole
        q=torch.linalg.qr(torch.randn(5,5,dtype=t.dtype)).Q
        rotated=torch.einsum('pijk,ia,jb,kc->pabc',t,q,q,q)
        np.testing.assert_allclose(signal_spectrum(rotated),signal_spectrum(t),atol=1e-12)
        self.assertLessEqual(float(moment_penalty(rotated,floor)[0]),1.)
        t[:,:,4,:]=0;t[:,:,:,4]=0;t[:,4,:,:]=0
        self.assertGreaterEqual(float(moment_penalty(t,floor)[0]),2.)

    def test_joint_gradient_and_pinned_dsreg_formula(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'CompositionalMVP'))
        from image_dsreg_adapter import _local_jacobians
        torch.manual_seed(2);h=torch.randn(96,5,dtype=torch.float64,requires_grad=True);x=torch.randn(96,6,dtype=h.dtype)
        actual=decoder_jacobians(h,x,k=16,anchors=12)
        expected=_local_jacobians(h.detach(),x,torch.arange(12),k=16,ridge=1e-3,chunk_size=12)
        torch.testing.assert_close(actual,expected)
        actual.abs().mean().backward();self.assertGreater(float(h.grad.norm()),0.)
        h.grad=None;t=moment_tensor(whiten_tensor(h),x);floor=signal_spectrum(t).detach()*.5
        loss,_=moment_penalty(t,floor);loss.backward();self.assertTrue(torch.isfinite(h.grad).all());self.assertGreater(float(h.grad.norm()),0.)

    def test_pair_functions_are_unshared(self):
        head=PairNet(4);u=torch.randn(12,5);before=head(u).detach().clone()
        with torch.no_grad():head.w[0]*=2
        after=head(u).detach();torch.testing.assert_close(after[:,1:],before[:,1:]);self.assertFalse(torch.equal(after[:,0],before[:,0]))


if __name__=='__main__':unittest.main()
