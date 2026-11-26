"""Declared joint extensions; neither is presented as an upstream DSReg API."""
import torch


def whiten_tensor(h,ridge=1e-4):
    h=h.double();h=h-h.mean(0);d=h.shape[1]
    c=h.T@h/len(h)+ridge*torch.eye(d,device=h.device,dtype=h.dtype)
    return torch.linalg.solve_triangular(torch.linalg.cholesky(c),h.T,upper=False).T


def decoder_jacobians(h,x,k=32,anchors=32,ridge=1e-3):
    """Pinned local-ridge formula, with gradients through codes and the solve.

    Nearest-neighbor indices are piecewise constant; only index selection detaches.
    The upstream implementation detaches all codes and cannot train an encoder.
    """
    n,d=h.shape;count=min(anchors,n);k=min(k,n-1)
    distance=torch.cdist(h[:count].detach(),h.detach())
    distance[torch.arange(count,device=h.device),torch.arange(count,device=h.device)]=float('inf')
    indices=distance.topk(k,largest=False).indices
    dh=h[indices]-h[:count,None];dx=x[indices]-x[:count,None]
    gram=dh.transpose(1,2)@dh;cross=dh.transpose(1,2)@dx
    return torch.linalg.solve(gram+ridge*torch.eye(d,dtype=h.dtype,device=h.device),cross).transpose(1,2)


def moment_tensor(u,x):
    """Residualized observable third-Hermite bank; no chosen anchor or factors."""
    n,d=u.shape;i,j=torch.triu_indices(d,d,1,device=u.device)
    f=torch.cat((torch.ones(n,1,device=u.device,dtype=u.dtype),u,(u*u-1)/2**.5,u[:,i]*u[:,j]),1)
    half=n//2;residual=[]
    for fit,test in [(slice(half,None),slice(0,half)),(slice(0,half),slice(half,None))]:
        gram=f[fit].T@f[fit]+1e-4*torch.eye(f.shape[1],device=u.device,dtype=u.dtype)
        coefficient=torch.linalg.solve(gram,f[fit].T@x[fit])
        residual.append(x[test]-f[test]@coefficient)
    r=torch.cat(residual);first=r.T@u/n;eye=torch.eye(d,device=u.device,dtype=u.dtype)
    t=torch.einsum('np,ni,nj,nk->pijk',r,u,u,u)/n
    return t-torch.einsum('pi,jk->pijk',first,eye)-torch.einsum('pj,ik->pijk',first,eye)-torch.einsum('pk,ij->pijk',first,eye)


def signal_spectrum(t):
    return torch.linalg.svdvals(t.permute(1,0,2,3).reshape(t.shape[1],-1))


def moment_penalty(t,floor,guard_weight=2.):
    d=t.shape[1];mask=torch.ones_like(t)
    for i in range(d):mask[:,i,i,i]=0
    total=t.square().sum();off=(t*mask).square().sum()
    ratio=off/(total+1e-12)
    spectrum=signal_spectrum(t)
    # Maximum barrier rather than sum: rank loss costs >=2, whereas every
    # orientation of the reference tensor has ratio <=1 and zero barrier.
    barrier=((floor-spectrum).clamp_min(0)/floor.clamp_min(1e-12)).square().max()
    return ratio+guard_weight*barrier,dict(off_diagonal=off,total_energy=total,spectrum=spectrum,ratio=ratio,barrier=barrier)
