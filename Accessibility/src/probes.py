"""Paired label-budget probes; tuning consumes n additional validation labels.

The complete degree<=2 Hermite basis has rotation-invariant Euclidean penalty.
No columnwise standardization is applied, which would break that invariance.
"""
import numpy as np
from scipy.linalg import eigh
from .moments import phi2

LAMBDAS=np.array([.001,.01,.1,1.,10.])

def ridge_fits(x,y,lambdas=LAMBDAS):
    # Unpenalized intercept; centering is equivariant under orthogonal feature maps.
    mu=x.mean(0);ym=y.mean(0);a=x-mu;b=y-ym;n=len(a)
    if x.shape[1]<=n:
        vals,vec=eigh(a.T@a/n,check_finite=False);vals=np.maximum(vals,0)
        rhs=vec.T@(a.T@b/n)
        coef=[vec@(rhs/(vals+lam).reshape((-1,)+(1,)*(rhs.ndim-1))) for lam in lambdas]
    else:
        vals,vec=eigh(a@a.T/n,check_finite=False);vals=np.maximum(vals,0);rhs=vec.T@b
        coef=[a.T@vec@(rhs/(vals+lam).reshape((-1,)+(1,)*(rhs.ndim-1)))/n for lam in lambdas]
    return [(c,ym-mu@c) for c in coef]

def fit_ridge(x,y,vx,vy):
    fits=ridge_fits(x,y);errors=[np.mean((vx@c+b-vy)**2) for c,b in fits]
    i=int(np.argmin(errors));return fits[i],float(LAMBDAS[i])

def sparse_path(x,y,max_terms):
    mu=x.mean(0);a=x-mu;ym=y.mean();b=y-ym;res=b.copy();chosen=[];fits=[]
    norms=np.maximum((a*a).sum(0),1e-20)
    for _ in range(min(max_terms,x.shape[1])):
        scores=(a.T@res)**2/norms;scores[chosen]=-np.inf;j=int(np.argmax(scores));chosen.append(j)
        coef=np.linalg.lstsq(a[:,chosen],b,rcond=None)[0];res=b-a[:,chosen]@coef
        fits.append((chosen.copy(),coef.copy(),float(ym-mu[chosen]@coef)))
    return fits

def quadratic_matrix(coef,d):
    # phi2 order: 1, linear, normalized diagonal H2, off-diagonal products.
    h=np.diag(coef[1+d:1+2*d]/np.sqrt(2));i,j=np.triu_indices(d,1)
    h[i,j]=h[j,i]=coef[1+2*d:]/2
    return h

def rank_two_predict(coef,bias,x):
    d=x.shape[1];h=quadratic_matrix(coef,d);vals,vec=np.linalg.eigh(h)
    # One positive and one negative mode yield an explicit (a^T x)(b^T x).
    pos=max(vals[-1],0.);neg=min(vals[0],0.)
    quad=pos*(x@vec[:,-1])**2+neg*(x@vec[:,0])**2
    intercept=bias+coef[0]-np.trace(h)
    return quad+intercept

def coordinate_indices(d,columns,limit=2):
    pairs=[(i,i) for i in range(d)]+[(i,j) for i in range(d) for j in range(i+1,d)]
    coords=[]
    for c in columns:
        for i in pairs[c]:
            if i not in coords and len(coords)<limit:coords.append(i)
    allowed=[k for k,p in enumerate(pairs) if all(i in coords for i in p)]
    return allowed,coords

def evaluate_readouts(u,y,vu,vy,tu,truth,sparse_terms=3):
    d=u.shape[1];f,vf,tf=[phi2(x) for x in (u,vu,tu)];offset=1+d
    path=sparse_path(f[:,offset:],y,sparse_terms)
    selected=int(np.argmin([np.mean((vf[:,offset:][:,ix]@c+b-vy)**2) for ix,c,b in path]))
    rows={}
    for label,fit in [('one_term',path[0]),('s_term',path[selected])]:
        ix,c,b=fit;pred=tf[:,offset:][:,ix]@c+b
        _,coords=coordinate_indices(d,ix,d)
        rows[label]=dict(excess_mse=float(np.mean((pred-truth)**2)),terms=len(ix),coordinates=len(coords),parameters=len(ix)+1)
    allowed,coords=coordinate_indices(d,path[0][0]);ix=np.array(allowed)+offset
    (c,b),lam=fit_ridge(f[:,ix],y,vf[:,ix],vy)
    rows['coordinate_limited']=dict(excess_mse=float(np.mean((tf[:,ix]@c+b-truth)**2)),terms=len(ix),coordinates=len(coords),parameters=len(ix)+1,lambda_=lam)
    fits=ridge_fits(f,y)
    errors=[np.mean((vf@c+b-vy)**2) for c,b in fits];i=int(np.argmin(errors));c,b=fits[i]
    rows['dense_ridge']=dict(excess_mse=float(np.mean((tf@c+b-truth)**2)),terms=f.shape[1]-1,coordinates=d,parameters=f.shape[1],lambda_=float(LAMBDAS[i]))
    errors=[np.mean((rank_two_predict(c,b,vu)-vy)**2) for c,b in fits];i=int(np.argmin(errors));c,b=fits[i]
    rows['rank_two_bilinear']=dict(excess_mse=float(np.mean((rank_two_predict(c,b,tu)-truth)**2)),terms=2,coordinates=d,parameters=2*d+1,lambda_=float(LAMBDAS[i]),fit='spectral rank-two truncation of ridge, not globally optimized rank constraint')
    return rows
