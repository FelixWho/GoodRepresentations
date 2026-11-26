import sys
from pathlib import Path
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import haar
from src.validation_design import cca_loss, structural_map, structural_derivative, AnchorRemovedWorld


class ValidationContracts(unittest.TestCase):
    def test_anchor_score_rejects_strong_signal_with_unresolved_axes(self):
        from src.anchor_selection import separation_score
        rank_one=np.diag([100.,0.,0.,0.])
        balanced=np.eye(4)
        self.assertEqual(separation_score(rank_one,rank_one),0.)
        self.assertEqual(separation_score(balanced,balanced),2.)
        # One missing component can be recovered by orthogonal completion;
        # two missing components leave a rotational ambiguity.
        self.assertGreater(separation_score(np.diag([1.,1.,1.,0.]),np.diag([1.,1.,1.,0.])),0.)

    def test_anchor_selection_ignores_diagnostic_and_is_scale_invariant(self):
        from src.anchor_selection import select_anchor
        rng=np.random.default_rng(8)
        q=haar(2,rng); blocks=[]
        for _ in range(3):
            z=rng.normal(size=(4000,2)); u=z@q
            x=np.column_stack((z[:,0]**2, (z**3-3*z)@np.array([.4,.8])))
            blocks.append((u,x))
        args=[a for block in blocks for a in block]
        a,info,_=select_anchor(*args,12,candidates=4)
        changed=args.copy(); changed[-1]=100*rng.normal(size=args[-1].shape)
        b,other,_=select_anchor(*changed,12,candidates=4)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(info['selected'],other['selected'])
        scaled=[v if i%2==0 else .25*v for i,v in enumerate(args)]
        c,scaled_info,_=select_anchor(*scaled,12,candidates=4)
        np.testing.assert_allclose(abs(a.T@c),np.eye(2),atol=1e-10)
        self.assertGreater(np.min(np.max(abs(q@a),axis=1)),.98)

    def test_cca_matches_symmetric_whitening_and_has_correct_gradient(self):
        rng=np.random.default_rng(33)
        a=torch.tensor(rng.normal(size=(21,3)),requires_grad=True)
        b=torch.tensor(rng.normal(size=(21,3)),requires_grad=True)
        def inverse(c):
            v,q=np.linalg.eigh(c)
            return (q/np.sqrt(v))@q.T
        x,y=[v.detach().numpy() for v in (a,b)]
        x,y=x-x.mean(0),y-y.mean(0); ridge=.001
        c=inverse(x.T@x/20+ridge*np.eye(3))@(x.T@y/20)@inverse(y.T@y/20+ridge*np.eye(3))
        self.assertAlmostEqual(float(cca_loss(a,b,ridge)), -np.linalg.svd(c,compute_uv=False).mean(),places=12)
        self.assertTrue(torch.autograd.gradcheck(lambda x,y:cca_loss(x,y,ridge),(a,b)))

    def test_cca_population_score_does_not_require_all_factors(self):
        from numpy.polynomial.hermite_e import hermegauss
        nodes,weights=hermegauss(7); weights=weights/np.sqrt(2*np.pi)
        x,e=np.meshgrid(nodes,nodes,indexing='ij'); w=weights[:,None]*weights[None,:]
        y=.9*x+np.sqrt(1-.9**2)*e
        def features(a):return np.stack((a,(a*a-1)/np.sqrt(2),(a**3-3*a)/np.sqrt(6)),axis=-1)
        cross=np.einsum('ij,ijk,ijl->kl',w,features(x),features(y))
        np.testing.assert_allclose(cross,np.diag([.9,.81,.729]),atol=1e-14)
        # Add Z2, omit Z3/Z4: four whitened functions score higher than all factors.
        self.assertGreater((np.trace(cross)+.7)/4, np.mean([.9,.7,.4,.15]))

    def test_absent_population_tensor_for_every_observed_coordinate(self):
        # Gaussian quadrature integrates the degree-eight products exactly.
        from numpy.polynomial.hermite_e import hermegauss
        nodes,weights=hermegauss(7); weights=weights/np.sqrt(2*np.pi)
        grid=np.array(np.meshgrid(*([nodes]*4),indexing='ij')).reshape(4,-1).T
        weight=np.prod(np.array(np.meshgrid(*([weights]*4),indexing='ij')),axis=0).ravel()
        q=haar(4,np.random.default_rng(2)); u=grid@q; eye=np.eye(4)
        for layout in ['sparse','dense']:
            x=structural_map(grid,layout,'absent')
            first=np.einsum('n,nm,ni->mi',weight,x,u)
            tensor=np.einsum('n,nm,ni,nj,nk->mijk',weight,x,u,u,u)
            tensor-=np.einsum('mi,jk->mijk',first,eye)+np.einsum('mj,ik->mijk',first,eye)+np.einsum('mk,ij->mijk',first,eye)
            np.testing.assert_allclose(tensor,0,atol=2e-13)
            covariance=x.T@(weight[:,None]*grid)
            self.assertEqual(np.linalg.matrix_rank(covariance),4)
        # Present control must actually have signal.
        x=structural_map(grid,'sparse','present')
        self.assertGreater(abs(np.sum(weight*x[:,0]*(grid[:,0]**3-3*grid[:,0]))),.3)

    def test_structural_maps_monotone_and_anchor_removal_preserves_block(self):
        z=np.linspace(-10,10,10001)[:,None]
        self.assertGreaterEqual(structural_derivative(z,'absent').min(), .4/np.sqrt(1.048)-1e-6)
        self.assertGreater(structural_derivative(z,'present').min(), .67)
        from src.nonlinear_world import NonlinearWorld
        spec=dict(name='d4_two_layer_nonlinear',rho=[.9,.7,.4,.15],warp_strength=.2,anchor='cubic')
        a=NonlinearWorld(spec).observation_pairs(30,'test',100)
        b=AnchorRemovedWorld(spec).observation_pairs(30,'test',100)
        np.testing.assert_array_equal(a[:,:,:-1],b)


if __name__=='__main__': unittest.main()
