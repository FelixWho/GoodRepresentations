"""SIGReg quadrature follows repository's official-MINIMAL normalization.

Training uses a finite, batch-scaled statistic per view. Evaluation also reports
the unscaled fresh-slice plug-in and unbiased U-statistic population discrepancies.
"""
import numpy as np
import torch

def quadrature(dtype=torch.float32,device=None):
    t=torch.linspace(0,3,17,dtype=dtype,device=device);phi=torch.exp(-t*t/2)
    w=torch.full((17,),6/16,dtype=dtype,device=device);w[[0,-1]]/=2
    return t,phi,w*phi

def sigreg(z,directions):
    t,p,w=quadrature(z.dtype,z.device)
    phase=(z@directions).unsqueeze(-1)*t
    c=phase.cos().mean(1);s=phase.sin().mean(1)
    return len(z[0])*(((c-p)**2+s*s)@w).mean()

def cross_covariance(z,epsilon=1e-5):
    a,b=z.double();a=a-a.mean(0);b=b-b.mean(0);n=len(a);eye=torch.eye(a.shape[1],dtype=a.dtype,device=a.device)
    ca=a.T@a/n;cb=b.T@b/n
    la=torch.linalg.cholesky(ca+epsilon*eye);lb=torch.linalg.cholesky(cb+epsilon*eye)
    aw=torch.linalg.solve_triangular(la,a.T,upper=False).T
    bw=torch.linalg.solve_triangular(lb,b.T,upper=False).T
    return aw.T@bw/n

def objective(z,method,directions,lam):
    reg=sigreg(z,directions);d=z.shape[-1]
    if method=='alignment': task=(z[0]-z[1]).square().mean()/4
    else:
        c=cross_covariance(z)
        if method=='linear_prediction':task=-c.square().sum()/(2*d)
        elif method=='logdet':
            sign,ld=torch.linalg.slogdet(torch.eye(d,dtype=c.dtype,device=c.device)-c@c.T)
            if sign<=0:raise FloatingPointError('Cross covariance infeasible; no silent clipping')
            task=ld/(4*d)
        else:raise ValueError(method)
    return (1-lam)*task+lam*reg,task,reg

def population_metrics(z,seed=901,slices=128):
    from .common import whitening
    rng=np.random.default_rng(seed);d=z.shape[-1];dirs=rng.normal(size=(d,slices));dirs/=np.linalg.norm(dirs,axis=0)
    t,p,w=[v.numpy() for v in quadrature(torch.float64)]
    views=[];white=[]
    for a in z:
        mu,wt,eig=whitening(a);white.append((a-mu)@wt)
        csum=np.zeros((slices,17));ssum=csum.copy()
        for b in np.array_split(a,max(1,len(a)//512)):
            phase=(b@dirs)[...,None]*t
            csum+=np.cos(phase).sum(0);ssum+=np.sin(phase).sum(0)
        c,s=csum/len(a),ssum/len(a);mag=c*c+s*s
        plugin=((c-p)**2+s*s)@w
        unbiased=((len(a)*mag-1)/(len(a)-1)-2*c*p+p*p)@w
        cov=np.cov(a,rowvar=False,bias=True)
        views.append(dict(mean_rms=float(np.sqrt(np.mean(mu**2))),covariance_rmse=float(np.linalg.norm(cov-np.eye(d))/np.sqrt(d)),
                          eigenvalues=eig,rank=int(np.linalg.matrix_rank(cov)),
                          gaussian_cf_plugin=float(plugin.mean()),gaussian_cf_unbiased=float(unbiased.mean())))
    c=white[0].T@white[1]/len(z[0]);sv=np.linalg.svd(c,compute_uv=False)
    logdet=float(-.5*np.log1p(-sv**2).sum()) if sv.max()<1 else None
    return dict(alignment_mse=float(np.mean((z[0]-z[1])**2)),cross_trace=float(np.trace(c)),
                optimal_linear_score=float(np.sum(c*c)),logdet=logdet,cross_singular_values=sv,
                logdet_clipped=False,views=views)
