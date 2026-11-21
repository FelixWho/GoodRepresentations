import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import torch
from numpy.polynomial.hermite import hermgauss
from src.data import World
from src.common import haar
from src.moments import phi2,hermite3,residualize,diagonalize,offdiag
from src.probes import fit_ridge,evaluate_readouts
from src.objectives import objective,sigreg

class Contracts(unittest.TestCase):
    def test_gaussian_channel_and_disjointness(self):
        w=World(dict(name='test',rho=[.9,.1],observation='gaussian'))
        _,z,_=w.evaluation_pairs(100000,'train');c=np.mean(z[0]*z[1],0)
        np.testing.assert_allclose(c,w.rho,atol=.015)
        np.testing.assert_allclose(np.var(z,axis=1),1,atol=.02)
        self.assertFalse(np.array_equal(z,w.evaluation_pairs(100000,'test')[1]))
    def test_haar(self):
        q=haar(8,np.random.default_rng(3));np.testing.assert_allclose(q.T@q,np.eye(8),atol=1e-14)
    def test_hermite_and_quartic_blindness(self):
        x,w=hermgauss(12);x*=np.sqrt(2);w/=np.sqrt(np.pi)
        z=np.array(np.meshgrid(x,x)).reshape(2,-1).T;weights=np.outer(w,w).ravel()
        f=phi2(z);np.testing.assert_allclose(f.T@(weights[:,None]*f),np.eye(6),atol=1e-12)
        t=(z[:,0]**2-1)*(z[:,1]**2-1)
        tensor=hermite3(z,t*weights*len(z));np.testing.assert_allclose(tensor,0,atol=1e-12)
        self.assertGreater(np.dot(weights,t*t),3.9)
    def test_crossfit_control_uses_other_fold(self):
        rng=np.random.default_rng(1);u=rng.normal(size=(500,3));t=phi2(u)@rng.normal(size=10)
        r,b=residualize(u,t);np.testing.assert_allclose(r,0,atol=1e-12)
        altered=t.copy();altered[250:]+=rng.normal(size=250)
        r2,_=residualize(u,altered)
        # Prediction on second fold must stay unchanged when only its outcomes change.
        np.testing.assert_allclose(altered[250:]-r2[250:],t[250:]-r[250:],atol=1e-12)
    def test_exact_tensor_joint_diagonalization(self):
        rng=np.random.default_rng(9);q=haar(8,rng);lam=np.linspace(.3,1.5,8)
        tensor=np.einsum('r,ir,jr,kr->ijk',lam,q,q,q);m=tensor.transpose(2,0,1)
        b,info=diagonalize(m,np.eye(8));self.assertLess(offdiag(m,b),1e-15)
        self.assertGreater(np.min(np.max(abs(b.T@q),axis=1)),1-1e-8)
    def test_dense_quadratic_rotation_invariance(self):
        rng=np.random.default_rng(5);x=rng.normal(size=(300,8));q=haar(8,rng);y=x[:,1]*x[:,4]+rng.normal(size=300)
        f=phi2(x);fr=phi2(x@q)
        np.testing.assert_allclose(f@f.T,fr@fr.T,atol=1e-12)
        (c,b),lam=fit_ridge(f[:40],y[:40],f[40:80],y[40:80]);(cr,br),lr=fit_ridge(fr[:40],y[:40],fr[40:80],y[40:80])
        self.assertEqual(lam,lr);np.testing.assert_allclose(f[80:]@c+b,fr[80:]@cr+br,atol=1e-10)
    def test_sigreg_matches_existing_implementation(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'SIGReg'))
        from sigreg_full_matrix import empirical_sigreg,torch_quadrature
        torch.manual_seed(2);z=torch.randn(2,32,3);directions=torch.randn(3,8);directions/=directions.norm(dim=0)
        a=sigreg(z,directions);b=empirical_sigreg(z,directions,torch_quadrature(32,torch.device('cpu'),torch.float32))
        torch.testing.assert_close(a,b)
    def test_all_objectives_update_actual_encoder(self):
        for method in ['alignment','logdet','linear_prediction']:
            torch.manual_seed(4);m=torch.nn.Linear(3,3);x=torch.randn(2,128,3);x[1]=.7*x[0]+.3*x[1]
            dirs=torch.randn(3,8);dirs/=dirs.norm(dim=0);before=m.weight.detach().clone()
            opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=0)
            loss,*_=objective(m(x),method,dirs,.1);loss.backward();self.assertTrue(torch.isfinite(m.weight.grad).all());opt.step()
            self.assertGreater(float((before-m.weight).norm()),0)
    def test_fresh_label_probe_can_recover_product(self):
        rng=np.random.default_rng(5);x=rng.normal(size=(1400,4));truth=x[:,1]*x[:,3]
        rows=evaluate_readouts(x[:512],truth[:512],x[512:800],truth[512:800],x[800:],truth[800:])
        self.assertLess(rows['one_term']['excess_mse'],1e-20)

if __name__=='__main__':unittest.main()
