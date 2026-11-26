"""Contracts for hidden edges, observable-only fitting and actual-law readers."""
import sys
from pathlib import Path
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.reusable import Signals,rng,PAIRS,fit_shared_moments,moment_features,whitening,downstream,fit_neural,neural_features


class ReusableContracts(unittest.TestCase):
    def test_unseen_pairs_never_enter_observations(self):
        s=Signals(0);z=rng(0,'test').normal(size=(128,5));n=np.zeros((128,16))
        spec=dict(strength=1.,noise=.1,unrelated=True)
        before=s.observe(z,spec,n)
        for k in np.flatnonzero(~s.observed):s.weights[5+2*k:7+2*k]*=9
        np.testing.assert_array_equal(s.observe(z,spec,n),before)
        self.assertEqual(s.observed.sum(),5)

    def test_odd_normalized_functions_and_missing_factor(self):
        s=Signals(1);z,w=np.polynomial.hermite.hermgauss(128);z*=np.sqrt(2);w/=np.sqrt(np.pi)
        for i in range(5):
            q=s.scalar(z,i);np.testing.assert_allclose(q,-s.scalar(-z,i));self.assertAlmostEqual(w@(q*q),1.,places=10)
        a=rng(1,'test').normal(size=(128,5));b=a.copy();b[:,0]+=3
        spec=dict(strength=1.,noise=0.,missing_factor=0)
        np.testing.assert_array_equal(s.observe(a,spec,np.zeros((128,16))),s.observe(b,spec,np.zeros((128,16))))

    def test_no_interaction_ablation_and_endpoint_estimator(self):
        s=Signals(2);z=rng(2,'test').normal(size=(4096,5));noise=np.zeros((len(z),16))
        null=s.observe(z,dict(strength=0.,noise=0.),noise)
        s.weights*=3
        np.testing.assert_array_equal(null,s.observe(z,dict(strength=0.,noise=0.),noise))
        state=fit_shared_moments(z,s.observe(z,dict(strength=1.,noise=0.),noise),2)
        f=moment_features(z,state,2);self.assertEqual(f.shape,(4096,10));self.assertTrue(np.isfinite(f).all())

    def test_actual_whitening_and_finite_label_reader(self):
        r=rng(3,'test');data={k:r.normal(size=(n,5)) for k,n in [('reference',512),('label_train',128),('label_validation',128),('test',512)]}
        f=lambda u:np.column_stack([u[:,i]*u[:,j] for i,j in PAIRS])
        m,w,e=whitening(f(data['reference']));v=(f(data['reference'])-m)@w
        np.testing.assert_allclose(v.T@v/len(v),np.eye(10),atol=1e-10)
        y={k:f(v) for k,v in data.items() if k!='reference'}
        cfg=dict(budgets=[32,128],noise_repetitions=1,approximation_n=128,covariance_cutoff=1e-8,ridge_grid=[0],norm_bound=2.)
        noise=[[np.zeros((128,10)),np.zeros((128,10))]]
        errors,g=downstream(f,data,y,cfg,noise)
        self.assertLess(errors[-1,:,:,0].max(),1e-10)

    def test_neural_fit_uses_observations_only(self):
        u=rng(4,'test').normal(size=(128,5));x=np.column_stack((u,u*u))
        cfg=dict(scalar_width=4,generic_width=8,head_width=10,learning_rate=.001,batch=32,steps=2,validation_every=1,alignment_weight=.1)
        for kind in ['shared','generic']:
            model,state=fit_neural(u,u,x,(u,u,x),u,cfg,4,kind,'combined','cpu')
            h=neural_features(model,state,u);self.assertEqual(h.shape,(128,10));self.assertTrue(np.isfinite(h).all())


if __name__=='__main__':unittest.main()

class DiagnosticContracts(unittest.TestCase):
    def test_covariance_refit_and_balanced_allocation(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from diagnose_order import fit_maps
        r=rng(8,'diagnostic');u=r.normal(size=(1024,5));ref=r.normal(size=(1024,5));v=.7*u+np.sqrt(1-.7**2)*r.normal(size=u.shape)
        heads={k:np.linalg.qr(r.normal(size=(370,30)))[0] for k in ['h360_m30_lambda10','hard_m30']}
        maps,states=fit_maps(u,v,ref,heads,1e-8)
        self.assertEqual(len(maps),6)
        for f,normal in maps.values():self.assertEqual(f(ref).shape,(1024,35))
        a=states['balanced_projection']
        for i in range(10):
            np.testing.assert_array_equal(a[:9*i,3*i:3*i+3],0)
            np.testing.assert_array_equal(a[9*(i+1):,3*i:3*i+3],0)
