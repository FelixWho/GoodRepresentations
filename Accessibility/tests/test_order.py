import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.order_features import META, WEIGHTS, bounded_parameters, features, capped_ridge, spectral, fit_heads, error_from_moments
from src.order_world import OrderWorld, stream
from vendor.order_reference.order_operator import center_and_covariance, estimate_order_matrix, generalized_order_diagnostics


class OrderContracts(unittest.TestCase):
    def test_polynomial_contrast_normalization(self):
        from numpy.polynomial.hermite_e import hermegauss
        x, w = hermegauss(4)
        w /= np.sqrt(2*np.pi)
        grid = np.array(np.meshgrid(*([x]*6), indexing='ij')).reshape(6, -1).T
        weights = np.prod(np.array(np.meshgrid(*([w]*6), indexing='ij')), axis=0).ravel()
        def fn(z):
            return np.column_stack((z[:,0], z[:,0]*z[:,1],
                (z[:,0]**2-1)/np.sqrt(2)*z[:,1]*(z[:,2]**3-3*z[:,2])/np.sqrt(6)))
        _, c = center_and_covariance(fn(grid[:,:3]), weights=weights)
        q = estimate_order_matrix(fn, grid[:,:3], grid[:,3:], 2, weights=weights)
        np.testing.assert_allclose(c, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(q, np.diag([0,0,1]), atol=1e-12)

    def test_full_span_cancellation_at_all_requested_strengths(self):
        for eps in (.1, .001, .000001):
            c = np.array([[1, np.sqrt(1-eps)], [np.sqrt(1-eps), 1]])
            q = np.diag([0,eps])
            for scaling in (np.eye(2), np.diag([.5,2])):
                d = generalized_order_diagnostics(scaling@c@scaling, scaling@q@scaling)
                self.assertAlmostEqual(d['largest_generalized_eigenvalue'], 1., places=8)
            self.assertAlmostEqual(generalized_order_diagnostics(c[1:,1:],q[1:,1:])['largest_generalized_eigenvalue'],eps)

    def test_dictionary_order_and_spectral_optimality(self):
        self.assertEqual(len(META), 370)
        self.assertEqual(sum(len(s)==2 for s,_ in META), 90)
        self.assertEqual(sum(len(s)==3 for s,_ in META), 270)
        self.assertTrue(np.array_equal(WEIGHTS[-10:], np.zeros(10)))
        rng=np.random.default_rng(11);x=rng.normal(size=(60,12));g=x.T@x/60
        a,e=spectral(g,np.r_[np.zeros(6),np.ones(6)],3,2.)
        objective=g+2*np.diag(np.r_[np.zeros(6),np.ones(6)])
        self.assertAlmostEqual(float(np.trace(a.T@objective@a)),np.linalg.eigvalsh(objective)[:3].sum(),places=12)

    def test_bounded_univariate_orthonormality(self):
        from scipy.integrate import quad
        p=bounded_parameters()
        def uni(z):
            q=np.tanh(p['slopes']*z)
            return np.r_[q@p['odd_transform'],(q*q-p['square_mean'])@p['even_transform']]
        g=np.array([[quad(lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)*uni(z)[i]*uni(z)[j],
                          -10,10,epsabs=1e-10)[0] for j in range(8)] for i in range(8)])
        np.testing.assert_allclose(g,np.eye(8),atol=2e-8)
        self.assertEqual(features(np.ones((3,5)),'bounded',p).shape,(3,640))

    def test_complete_head_bank_and_sufficient_statistic_risks(self):
        rng=np.random.default_rng(19)
        fit=rng.normal(size=(2,100,5));validation=rng.normal(size=(2,80,5))
        heads,selected,_=fit_heads(fit,validation,bounded_parameters(),
            dict(widths=[10],lambda_grid=[0,100],leakage_target=.05),rng)
        self.assertEqual(heads['base']['reference_leakage']['eta'],0.)
        self.assertEqual(heads['full_pairs90']['width'],90)
        self.assertTrue(all(v is not None for v in selected.values()))
        x=rng.normal(size=(100,7));y=rng.normal(size=(100,3));beta=rng.normal(size=(7,3))
        value=error_from_moments(beta,x.T@x/100,x.T@y/100,np.mean(y*y,axis=0))
        np.testing.assert_allclose(value,np.mean((x@beta-y)**2,axis=0),atol=1e-12)

    def test_capped_reader_and_eval_split(self):
        rng=np.random.default_rng(8);x=rng.normal(size=(30,8));v=rng.normal(size=(30,8))
        truth=rng.normal(size=(8,3))*10
        b,norm,_,mult=capped_ridge(x,x@truth,v,v@truth,[0],2.)
        np.testing.assert_allclose(norm,2.,atol=1e-9)
        xc=x-x.mean(0);yc=x@truth-(x@truth).mean(0)
        gradient=xc.T@(xc@b[1:]-yc)/len(x)+b[1:]*mult
        np.testing.assert_allclose(gradient,0,atol=1e-10)
        spec=dict(name='order_test',rho=[.9,.7,.55,.4,.15],warp_strength=.2,anchor='cubic')
        w=OrderWorld(spec,'order_front_v1/test',0)
        plus,minus=w.parity(100,'source',1),w.parity(100,'target',-1)
        self.assertTrue(np.all(np.prod(np.sign(plus),axis=1)==1))
        self.assertTrue(np.all(np.prod(np.sign(minus),axis=1)==-1))
        self.assertEqual(w.observation_pairs(10,'pretrain').shape,(2,10,6))
        self.assertNotEqual(stream('a','train',0),stream('a','test',0))


if __name__=='__main__':unittest.main()
