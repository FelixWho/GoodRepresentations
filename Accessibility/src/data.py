"""Static Gaussian-channel views; latents only exposed through the evaluation API."""
import numpy as np
from .common import seed

class World:
    def __init__(self,spec):
        self.spec=spec;self.rho=np.array(spec['rho']);self.d=len(self.rho)
        rng=np.random.default_rng(seed('renderer',spec['name']))
        self.A=rng.normal(size=(2*self.d,self.d))/np.sqrt(self.d)
        assert np.linalg.matrix_rank(self.A)==self.d
        self.weights=np.linspace(1.,2.1,self.d)/np.sqrt(self.d/4)
        self.beta=np.linspace(.12,.24,self.d)

    def anchor(self,z,mode=None):
        mode=mode or self.spec.get('anchor','cubic')
        strength=self.spec.get('anchor_strength',1.)
        if mode=='nonpolynomial': nonlinear=np.linspace(.2,.4,self.d)*np.sin(2*z)
        elif mode=='none': nonlinear=np.zeros_like(z)
        elif mode=='repeated': nonlinear=(.18/self.weights)*(z**3-3*z)
        else: nonlinear=self.beta*(z**3-3*z)
        t=(z+strength*nonlinear)@self.weights
        t+=3.*np.sum(z*np.roll(z,-1,axis=1),axis=1)/np.sqrt(self.d)
        if mode=='quartic': t+=3.*(z[:,0]**2-1)*(z[:,1]**2-1)
        return t

    def observe(self,z):
        if self.spec['observation']=='gaussian': return z.copy()
        return np.column_stack((z@self.A.T,self.anchor(z)))

    def evaluation_pairs(self,n,split,rep=0):
        rng=np.random.default_rng(seed(self.spec['name'],split,rep))
        shared=rng.normal(size=(n,self.d));e=rng.normal(size=(2,n,self.d))
        z=np.sqrt(self.rho)*shared[None]+np.sqrt(1-self.rho)*e
        return np.stack([self.observe(v) for v in z]),z,shared

    def observation_pairs(self,n,split,rep=0):
        return self.evaluation_pairs(n,split,rep)[0]

    def public_anchor(self,x):
        # On Gaussian input no nonlinear anchor is supplied: explicit negative condition.
        return x[:,-1] if self.spec['observation']!='gaussian' else x.sum(1)/np.sqrt(self.d)

    def metadata(self):return dict(spec=self.spec,A=self.A,weights=self.weights,beta=self.beta,
                                   gamma=3.,seed_scheme='sha256(name|split|rep), first32 bits',
                                   gaussian_anchor='sum(X)/sqrt(d)',nonlinear_anchor='last observed coordinate')
