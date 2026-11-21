"""Unlabeled Hermite contractions with disjoint preprocessing and cross-fitting."""
import numpy as np

def phi2(u):
    n,d=u.shape;i,j=np.triu_indices(d,1)
    return np.column_stack((np.ones(n),u,(u*u-1)/np.sqrt(2),u[:,i]*u[:,j]))

def hermite3(u,t):
    n,d=u.shape;eye=np.eye(d);first=np.mean(t[:,None]*u,axis=0)
    tensor=np.einsum('n,ni,nj,nk->ijk',t,u,u,u,optimize=True)/n
    return tensor-np.einsum('i,jk->ijk',first,eye)-np.einsum('j,ik->ijk',first,eye)-np.einsum('k,ij->ijk',first,eye)

def residualize(u,t):
    f=phi2(u);h=len(u)//2;r=np.empty(len(u));coeff=[]
    for train,test in [(slice(0,h),slice(h,None)),(slice(h,None),slice(0,h))]:
        b=np.linalg.lstsq(f[train],t[train],rcond=None)[0];coeff.append(b);r[test]=t[test]-f[test]@b
    return r,np.mean(coeff,axis=0)

def matrices(tensor,vectors): return np.einsum('ijk,rk->rij',tensor,vectors)

def offdiag(m,q):
    a=np.einsum('ai,kab,bj->kij',q,m,q,optimize=True)
    # Explicit masking avoids cancellation near an exact diagonal solution.
    a[:,np.arange(len(q)),np.arange(len(q))]=0
    return float(np.sum(a*a))

def diagonalize(m,initial,sweeps=80,tolerance=1e-9):
    q=initial.copy();a=np.einsum('ai,kab,bj->kij',q,m,q,optimize=True)
    converged=False
    for sweep in range(sweeps):
        max_angle=0.
        for i in range(len(q)):
            for j in range(i+1,len(q)):
                h=np.stack((a[:,i,i]-a[:,j,j],2*a[:,i,j]));_,v=np.linalg.eigh(h@h.T);v=v[:,-1]
                if v[0]<0:v=-v
                angle=.5*np.arctan2(v[1],v[0]);max_angle=max(max_angle,abs(angle))
                if abs(angle)<tolerance:continue
                c,s=np.cos(angle),np.sin(angle);r=np.eye(len(q));r[i,i]=r[j,j]=c;r[i,j]=-s;r[j,i]=s
                a=np.einsum('ai,kab,bj->kij',r,a,r,optimize=True);q=q@r
        if max_angle<tolerance:converged=True;break
    return q,dict(sweeps=sweep+1,converged=converged,last_max_angle=float(max_angle),train_offdiag=offdiag(m,q))

def recover(u,t,vu,vt,du,dt,seed=0):
    rng=np.random.default_rng(seed);d=u.shape[1];v=rng.normal(size=d);v/=np.linalg.norm(v)
    residual,beta=residualize(u,t)
    tensors={'raw':hermite3(u,t),'residual':hermite3(u,residual)}
    validation={'raw':hermite3(vu,vt),'residual':hermite3(vu,vt-phi2(vu)@beta)}
    diagnostics={'raw':hermite3(du,dt),'residual':hermite3(du,dt-phi2(du)@beta)}
    rotations={'none':np.eye(d)};info={}
    for kind,tensor in tensors.items():
        allm=matrices(tensor,np.eye(d));valm=matrices(validation[kind],np.eye(d));dm=matrices(diagnostics[kind],np.eye(d))
        _,single=np.linalg.eigh(matrices(tensor,v[None])[0])
        starts=[np.eye(d),single]
        eigen=[np.linalg.eigh(m) for m in allm]
        starts.append(max(eigen,key=lambda ev:np.min(np.diff(ev[0])))[1])
        candidates=[diagonalize(allm,q) for q in starts]
        scores=[offdiag(valm,q) for q,_ in candidates];idx=int(np.argmin(scores))
        for suffix,q in [('single',single),('joint',candidates[idx][0])]:
            key=kind+'_'+suffix;rotations[key]=q
            info[key]=dict(train_offdiag=offdiag(allm,q),selection_offdiag=offdiag(valm,q),heldout_offdiag=offdiag(dm,q),
                           heldout_energy=float(np.sum(dm*dm)),heldout_relative_offdiag=offdiag(dm,q)/max(float(np.sum(dm*dm)),1e-30),
                           selected_restart=idx if suffix=='joint' else None,restarts=[a for _,a in candidates] if suffix=='joint' else [])
    info['crossfit']=dict(fold_sizes=[len(u)//2,len(u)-len(u)//2],control_coefficients=beta,
                          preprocessing='separate split',selection='independent unlabeled split',diagnostics='third independent split')
    return rotations,info

def oracle_rotation(u,z):
    a,_,b=np.linalg.svd(u.T@z);return a@b

def axis_metrics(u,z):
    from scipy.optimize import linear_sum_assignment
    corr=(u-u.mean(0)).T@(z-z.mean(0))/len(u)
    i,j=linear_sum_assignment(-abs(corr));mapped=np.empty_like(u)
    for a,b in zip(i,j):mapped[:,b]=u[:,a]*(1 if corr[a,b]>=0 else -1)
    p,q=np.triu_indices(u.shape[1],1)
    return dict(axis_mse=float(np.mean((mapped-z)**2)),pair_product_mse=float(np.mean((mapped[:,p]*mapped[:,q]-z[:,p]*z[:,q])**2)),
                signed_permutation_used_for_evaluation_only=True)
