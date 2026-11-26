"""Select linear observation anchors without accessing factor labels."""
import numpy as np
from .moments import phi2, hermite3, matrices, diagonalize, offdiag, recover


def residual_bank(u, x):
    f=phi2(u); half=len(u)//2; residual=np.empty_like(x); coefficients=[]
    for train,test in [(slice(0,half),slice(half,None)),(slice(half,None),slice(0,half))]:
        beta=np.linalg.lstsq(f[train],x[train],rcond=None)[0]
        residual[test]=x[test]-f[test]@beta; coefficients.append(beta)
    return residual,np.mean(coefficients,axis=0)


def tensor_bank(u, x):
    return np.stack([hermite3(u,x[:,j]) for j in range(x.shape[1])])


def separation_score(train_diagonal, heldout_diagonal):
    """Weakest reproducible separation of joint-diagonal signatures.

    Two unresolved axes have identical signatures even when other axes carry
    strong signal. Total tensor energy alone cannot detect that degeneracy.
    """
    i,j=np.triu_indices(train_diagonal.shape[1],1)
    return float(np.min(np.sum((train_diagonal[:,i]-train_diagonal[:,j])*
                               (heldout_diagonal[:,i]-heldout_diagonal[:,j]),axis=0)))


def select_anchor(u,x,vu,vx,du,dx,random_seed,candidates=32):
    """Fit on u/x, select on vu/vx, diagnose on du/dx only after selection."""
    rng=np.random.default_rng(random_seed); d=u.shape[1]; p=x.shape[1]
    random=rng.normal(size=(candidates,p)); random/=np.linalg.norm(random,axis=1)[:,None]
    projections=np.vstack((np.eye(p),random))
    residual,beta=residual_bank(u,x)
    train=tensor_bank(u,residual); validation=tensor_bank(vu,vx-phi2(vu)@beta)
    variance=np.mean((residual@projections.T)**2,axis=0)
    records=[]; rotations=[]
    for index,a in enumerate(projections):
        tensor=np.einsum('p,pijk->ijk',a,train)
        vtensor=np.einsum('p,pijk->ijk',a,validation)
        m=matrices(tensor,np.eye(d)); vm=matrices(vtensor,np.eye(d))
        if variance[index]<1e-25:
            rotations.append(np.eye(d)); records.append(dict(index=index,score=0.,zero_variance=True)); continue
        v=rng.normal(size=d); v/=np.linalg.norm(v)
        _,single=np.linalg.eigh(matrices(tensor,v[None])[0])
        eigen=[np.linalg.eigh(a) for a in m]
        starts=[np.eye(d),single,max(eigen,key=lambda e:np.min(np.diff(e[0])))[1]]
        fits=[diagonalize(m,q) for q in starts]
        best=int(np.argmin([offdiag(vm,q) for q,_ in fits])); q,fit=fits[best]
        td=np.diagonal(np.einsum('ai,kab,bj->kij',q,m,q),axis1=1,axis2=2)
        vd=np.diagonal(np.einsum('ai,kab,bj->kij',q,vm,q),axis1=1,axis2=2)
        score=(separation_score(td,vd)-offdiag(vm,q))/variance[index]
        rotations.append(q)
        records.append(dict(index=index,score=float(score),selection_offdiag=offdiag(vm,q),
                            train_variance=float(variance[index]),selected_restart=best,fit=fit))
    selected=int(np.argmax([r['score'] for r in records])); q=rotations[selected]
    # This split has not been touched until the winner is fixed.
    dt=hermite3(du,(dx-phi2(du)@beta)@projections[selected]); dm=matrices(dt,np.eye(d))
    info=dict(selected=selected,selected_kind='coordinate' if selected<p else 'random_projection',
              selection_score='minimum paired diagonal-signature separation minus validation offdiagonal energy, divided by training residual variance',
              selected_projection=projections[selected],candidates=records,projections=projections,
              diagnostic_energy=float(np.sum(dm*dm)),diagnostic_offdiag=offdiag(dm,q),
              diagnostic_relative_offdiag=offdiag(dm,q)/max(float(np.sum(dm*dm)),1e-30),
              latent_labels_used=False,diagnostic_used_for_selection=False)
    return q,info,random[0]


def recover_anchors(u,x,vu,vx,du,dx,random_seed,candidates=32,designated=False):
    q,info,random=select_anchor(u,x,vu,vx,du,dx,random_seed,candidates)
    rotations,diagnostics=recover(u,x@random,vu,vx@random,du,dx@random,random_seed)
    output={'none':np.eye(u.shape[1]),'random_raw':rotations['raw_joint'],
            'random_residual':rotations['residual_joint'],'automatic':q}
    details={'automatic':info,'random':diagnostics,'random_projection':random}
    if designated:
        rots,diag=recover(u,x[:,-1],vu,vx[:,-1],du,dx[:,-1],random_seed)
        output['designated']=rots['residual_joint']; details['designated']=diag
    return output,details
