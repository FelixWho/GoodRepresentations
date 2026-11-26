import unittest
import numpy as np
from src.diagnostic_decoders import ridge_predict, kernel_features, kernel_predict


class DiagnosticReaders(unittest.TestCase):
    def test_affine_recovery_on_disjoint_examples(self):
        r = np.random.default_rng(4)
        x,v,t = [r.normal(size=(n,4)) for n in [50,30,40]]
        beta = r.normal(size=(4,3))
        pred,_ = ridge_predict(x,x@beta+2,v,v@beta+2,t)
        np.testing.assert_allclose(pred,t@beta+2,atol=1e-10)

    def test_full_center_kernel_factorization(self):
        r = np.random.default_rng(8)
        x,v,t = [r.normal(size=(n,2)) for n in [20,12,15]]
        y = np.sin(x[:,:1])
        pred,state = kernel_predict(x,y,v,np.sin(v[:,:1]),t,9,centers=20)
        c,w = state['centers'],state['whitening']
        k = kernel_features(c,c,state['bandwidth'])
        np.testing.assert_allclose((k@w)@(k@w).T,k,atol=1e-8)
        self.assertTrue(state['exact_kernel_span'])
        self.assertTrue(np.isfinite(pred).all())

    def test_center_budget_is_explicit(self):
        r = np.random.default_rng(3)
        x = r.normal(size=(24,2))
        _,state = kernel_predict(x,x,x+1,x+1,x,5,centers=8)
        self.assertFalse(state['exact_kernel_span'])
        self.assertEqual(len(state['centers']),8)


if __name__=='__main__':
    unittest.main()
