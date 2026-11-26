"""Fixed controls for the reliability and anchor-assumption experiments."""
import numpy as np
import torch
from .nonlinear_world import NonlinearWorld
from .baselines import dependency_matrix


def cca_loss(a, b, ridge=1e-5):
    """Negative mean canonical correlation, using regularized sample covariance."""
    a, b = a.double(), b.double()
    a, b = a-a.mean(0), b-b.mean(0)
    n = len(a)-1
    eye = torch.eye(a.shape[1], dtype=a.dtype, device=a.device)
    la = torch.linalg.cholesky(a.T @ a/n + ridge*eye)
    lb = torch.linalg.cholesky(b.T @ b/n + ridge*eye)
    aw = torch.linalg.solve_triangular(la, a.T, upper=False)
    bw = torch.linalg.solve_triangular(lb, b.T, upper=False)
    return -torch.linalg.svdvals(aw @ bw.T/n).mean()


class AnchorRemovedWorld(NonlinearWorld):
    def observe(self, z):
        return super().observe(z)[:, :-1]

    def metadata(self):
        return dict(super().metadata(), engineered_anchor_removed=True)


def structural_map(z, layout, signal):
    """Injective maps, with H3 present or identically absent in every projection."""
    if signal == 'present':
        f = z + .1*(z**3-3*z)
        scale = np.sqrt(1+.1**2*6)
    elif signal == 'absent':
        f = z + .02*(z**5-10*z**3+15*z)
        scale = np.sqrt(1+.02**2*120)
    else:
        raise ValueError(signal)
    return f @ dependency_matrix(z.shape[1], layout).T / scale


def structural_derivative(z, signal):
    if signal == 'present':
        return (1+.3*(z*z-1))/np.sqrt(1+.1**2*6)
    return (1+.1*(z**4-6*z*z+3))/np.sqrt(1+.02**2*120)
