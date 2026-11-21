"""Compare unlabeled Hermite-moment estimators on identical data budgets.

All representations are constructed U=QZ, not trained JEPAs. Q and latent Z
enter data generation and final evaluation only. Methods use U and an observed
scalar anchor. No method is tuned using factor labels.
"""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linear_sum_assignment


def phi2(u):
    n, d = u.shape
    columns = [np.ones(n)] + [u[:, i] for i in range(d)]
    columns += [(u[:, i]**2-1)/np.sqrt(2) for i in range(d)]
    columns += [u[:, i]*u[:, j] for i in range(d) for j in range(i+1, d)]
    return np.stack(columns, axis=1)


def hermite3_moment(u, t):
    n, d = u.shape
    tensor = np.einsum('n,ni,nj,nk->ijk', t, u, u, u, optimize=True)/n
    first = np.mean(t[:, None]*u, axis=0)
    ident = np.eye(d)
    tensor -= np.einsum('i,jk->ijk', first, ident)
    tensor -= np.einsum('j,ik->ijk', first, ident)
    tensor -= np.einsum('k,ij->ijk', first, ident)
    return tensor


def residualize_crossfit(u, t, weighted=False):
    n, d = u.shape
    features = phi2(u)
    residual = np.empty(n)
    half = n//2
    folds = [(slice(0,half),slice(half,n)), (slice(half,n),slice(0,half))]
    for train, test in folds:
        x, y = features[train], t[train]
        if weighted:
            r = np.sum(u[train]**2, axis=1)
            weight = r**3-6*r*r+3*(d+2)*r
            sw = np.sqrt(np.maximum(weight, 0))
            x = x*sw[:,None]; y = y*sw
        coefficient = np.linalg.lstsq(x, y, rcond=None)[0]
        residual[test] = t[test]-features[test]@coefficient
    return residual


def offdiagonal_energy(matrices, basis):
    rotated = np.einsum('ai,kab,bj->kij', basis, matrices, basis, optimize=True)
    diag = np.diagonal(rotated, axis1=1, axis2=2)
    return float(np.sum(rotated**2)-np.sum(diag**2))


def jacobi_jd(matrices, initial, max_sweeps=80, tolerance=1e-9):
    """Symmetric orthogonal joint diagonalization by Jacobi plane rotations."""
    basis=initial.copy()
    a=np.einsum('ai,kab,bj->kij',basis,matrices,basis,optimize=True)
    d=a.shape[1]
    for sweep in range(max_sweeps):
        max_angle=0.
        for i in range(d):
            for j in range(i+1,d):
                h=np.stack([a[:,i,i]-a[:,j,j],2*a[:,i,j]],axis=0)
                gram=h@h.T
                vals,vecs=np.linalg.eigh(gram)
                direction=vecs[:,-1]
                if direction[0]<0: direction=-direction
                angle=.5*np.arctan2(direction[1],direction[0])
                if abs(angle)<tolerance: continue
                max_angle=max(max_angle,abs(angle))
                c,s=np.cos(angle),np.sin(angle)
                rotation=np.eye(d)
                rotation[i,i]=c; rotation[j,j]=c
                rotation[i,j]=-s; rotation[j,i]=s
                a=np.einsum('ai,kab,bj->kij',rotation,a,rotation,optimize=True)
                basis=basis@rotation
        if max_angle<tolerance: break
    return basis


def recover_joint(tensor, v):
    matrices=tensor.transpose(2,0,1)
    one=np.tensordot(tensor,v,axes=(2,0))
    _, eigv=np.linalg.eigh(one)
    starts=[np.eye(len(v)),eigv]
    best_gap=-np.inf; best=None
    for matrix in matrices:
        values,vectors=np.linalg.eigh(matrix)
        gap=np.min(np.diff(values))
        if gap>best_gap:best_gap=gap;best=vectors
    starts.append(best)
    candidates=[jacobi_jd(matrices,initial) for initial in starts]
    scores=[offdiagonal_energy(matrices,q) for q in candidates]
    return candidates[int(np.argmin(scores))]


def evaluate(basis, q):
    correlation=basis.T@q
    ii,jj=linear_sum_assignment(-np.abs(correlation))
    matched=np.empty_like(q)
    for i,j in zip(ii,jj):
        sign=1. if correlation[i,j]>=0 else -1.
        matched[:,j]=sign*basis[:,i]
    a=matched.T@q
    errors=[2-2*(a[i,i]*a[j,j]+a[i,j]*a[j,i])
            for i in range(len(q)) for j in range(i+1,len(q))]
    return {'mcc':float(np.mean(np.diag(a))),
            'mean_product_mse':float(np.mean(errors)),
            'total_axis_mse':float(np.linalg.norm(a-np.eye(len(q)))**2)}


def scenario(rng,n,d,model,gamma):
    q,_=np.linalg.qr(rng.standard_normal((d,d)))
    v=rng.standard_normal(d);v/=np.linalg.norm(v)
    z=rng.standard_normal((n,d));u=z@q.T
    weights=np.linspace(1.,2.1,d)/np.sqrt(d/4)
    if model=='cubic':
        beta=np.linspace(.12,.24,d)
        univariate=z+beta*(z**3-3*z)
        lam=6*beta*weights
    elif model=='nonpolynomial':
        amplitude=np.linspace(.2,.4,d)
        univariate=z+amplitude*np.sin(2*z)
        lam=-8*np.exp(-2)*amplitude*weights
    else:raise ValueError(model)
    anchor=univariate@weights
    interaction=sum(z[:,i]*z[:,(i+1)%d] for i in range(d))/np.sqrt(d)
    anchor=anchor+gamma*interaction
    population=np.einsum('r,ir,jr,kr->ijk',lam,q,q,q)
    return u,anchor,q,v,population,lam


def main():
    seed=26112173
    repetitions=12
    records=[]
    for model in ['cubic','nonpolynomial']:
      for d in [4,8]:
       for n in [2000,10000,50000]:
        for rep in range(repetitions):
          # Same random state across methods and model variants is intentional.
          rng=np.random.default_rng(seed+100000*d+1000*rep+n)
          u,t,q,v,pop,lam=scenario(rng,n,d,model,3.)
          raw=hermite3_moment(u,t)
          ols=hermite3_moment(u,residualize_crossfit(u,t,weighted=False))
          weighted=hermite3_moment(u,residualize_crossfit(u,t,weighted=True))
          tensors={'raw_single':raw,'raw_joint':raw,
                   'residual_single':ols,'residual_joint':ols,
                   'weighted_residual_joint':weighted}
          for method,tensor in tensors.items():
            if method.endswith('single'):
                _,basis=np.linalg.eigh(np.tensordot(tensor,v,axes=(2,0)))
            else:basis=recover_joint(tensor,v)
            metrics=evaluate(basis,q)
            records.append({'model':model,'d':d,'n':n,'rep':rep,
                            'method':method,'moment_frobenius_error':float(np.linalg.norm(tensor-pop)),
                            **metrics})
        print(model,d,n,'complete',flush=True)
    summaries=[]
    for model in ['cubic','nonpolynomial']:
      for d in [4,8]:
       for n in [2000,10000,50000]:
        for method in ['raw_single','raw_joint','residual_single','residual_joint','weighted_residual_joint']:
          subset=[r for r in records if (r['model'],r['d'],r['n'],r['method'])==(model,d,n,method)]
          err=np.array([r['mean_product_mse'] for r in subset])
          tensor_err=np.array([r['moment_frobenius_error'] for r in subset])
          summaries.append({'model':model,'d':d,'n':n,'method':method,
             'mean_product_mse':float(err.mean()),'median_product_mse':float(np.median(err)),
             'standard_error':float(err.std(ddof=1)/np.sqrt(len(err))),
             'mean_moment_squared_error':float(np.mean(tensor_err**2))})
    result={'description':'Constructed frozen U=QZ; common unlabeled sample budgets, no label-based selection.',
            'seed':seed,'repetitions':repetitions,'interaction_strength':3.,
            'summaries':summaries,'records':records}
    path=Path(__file__).with_name('comparison_results.json')
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(path)


if __name__=='__main__':main()
