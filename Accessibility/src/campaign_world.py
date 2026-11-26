"""Original-observation reuse worlds with an exact absent-edge certificate."""
import numpy as np
from scipy.linalg import expm
from scipy.special import erf,ndtr
from .reusable import Signals,PAIRS
from .order_world import stream


def random(seed,name):
    return np.random.default_rng(stream('reuse_campaign_v1',name,seed))


class ReuseWorld(Signals):
    def __init__(self,seed,family='tanh',unrelated=False,noise=.05,strength=1.,sensitivity=1.):
        super().__init__(10000+seed)
        self.seed,self.family,self.unrelated=seed,family,unrelated
        self.noise,self.strength,self.sensitivity=noise,strength,sensitivity
        r=random(seed,'renderer')
        self.cubic=r.uniform(.1,.3,5)
        # Dense LINEAR mixing only: it cannot generate an absent pair term.
        self.mixing=np.linalg.qr(r.normal(size=(16,10)))[0]
        z,w=np.polynomial.hermite.hermgauss(128)
        f=self.raw_scalar(np.sqrt(2)*z[:,None,None]*self.slopes*sensitivity)
        f=(f*self.weights).sum(-1)
        self.scale=np.sqrt(w@(f*f)/np.sqrt(np.pi))

    def raw_scalar(self,x):
        if self.family=='tanh':return np.tanh(x)
        if self.family=='erf':return erf(x/np.sqrt(2))
        if self.family=='rational':return x/np.sqrt(1+x*x)
        raise ValueError(self.family)

    def scalar(self,z,which):
        return (self.raw_scalar(z[:,None]*self.slopes[which]*self.sensitivity)*self.weights[which]).sum(-1)/self.scale[which]

    def observe(self,z,scenario=None,noise=None):
        spec=scenario or {};strength=spec.get('strength',self.strength)
        unrelated=spec.get('unrelated',self.unrelated)
        additive=(z+self.cubic*z**3)/np.sqrt(1+6*self.cubic+15*self.cubic**2)
        pair=np.column_stack([self.pair(z,k,unrelated) for k in np.flatnonzero(self.observed)])
        x=np.column_stack((additive,strength*pair))@self.mixing.T
        if noise is not None:x=x+spec.get('noise',self.noise)*noise
        return x

    def sample(self,n,name,rho=None,sign_flip=False):
        r=random(self.seed,name);za=r.normal(size=(n,5))
        if rho is None:zb=za.copy()
        else:
            rho=np.array(rho);zb=za*rho+np.sqrt(1-rho*rho)*r.normal(size=za.shape)
        if sign_flip:zb*=r.choice([-1.,1.],size=(n,1))
        x=np.stack([self.observe(z,noise=r.normal(size=(n,16))) for z in [za,zb]])
        return x,np.stack((za,zb))

    def metadata(self):
        return dict(seed=self.seed,family=self.family,unrelated=self.unrelated,noise=self.noise,
            strength=self.strength,sensitivity=self.sensitivity,observed=self.observed,cubic=self.cubic,mixing=self.mixing,
            no_affine_latent_readout='Odd/even parity separates additive cubics from pair terms; independent nonzero cubic coefficients force every affine latent coefficient to vanish.',
            absent_edges='Every channel is a linear sum of univariates and the five specified pairs; no nonlinear transform follows this sum.')


def distort(z,kind,strength,seed,split):
    if kind=='identity':return z.copy()
    if kind=='rotation':
        k=random(seed,'distortion_rotation').normal(size=(5,5));k=k-k.T;k/=np.linalg.norm(k,2)
        return z@expm(strength*k)
    if kind=='nonlinear_mixing':
        angle=2*np.pi*strength*ndtr(z[:,0]);c,s=np.cos(angle),np.sin(angle);u=z.copy()
        u[:,1]=c*z[:,1]-s*z[:,2];u[:,2]=s*z[:,1]+c*z[:,2]
        return u
    if kind=='coordinatewise':
        return (z+strength*z**3)/np.sqrt(1+6*strength+15*strength**2)
    if kind=='noise':
        return (z+strength*random(seed,'distortion_noise_'+split).normal(size=z.shape))/np.sqrt(1+strength**2)
    raise ValueError(kind)
