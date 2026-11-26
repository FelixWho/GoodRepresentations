"""Observable-only interaction fitting; simulator and downstream readers are separate."""
from itertools import combinations
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh
import torch
from torch import nn
from .order_world import stream
from .order_features import capped_ridge, error_from_moments

PAIRS = tuple(combinations(range(5), 2))


def rng(seed, name):
    return np.random.default_rng(stream('reusable_interactions_v1', name, seed))


class Signals:
    """Evaluator-owned world. Fitting receives only its mixed noisy observations."""
    def __init__(self, seed):
        r = rng(seed, 'signals')
        cycle = r.permutation(5)
        edges = {tuple(sorted((cycle[i], cycle[(i+1)%5]))) for i in range(5)}
        self.observed = np.array([pair in edges for pair in PAIRS])
        self.slopes = r.uniform(.5, 3.5, (25, 4))
        self.weights = r.normal(size=(25, 4))
        z, w = np.polynomial.hermite.hermgauss(128)
        f = (np.tanh(np.sqrt(2)*z[:, None, None]*self.slopes)*self.weights).sum(-1)
        self.scale = np.sqrt(w @ (f*f)/np.sqrt(np.pi))
        self.additive = r.normal(size=(5, 16))/np.sqrt(5)
        self.interaction = r.normal(size=(10, 16))/np.sqrt(5)

    def scalar(self, z, which):
        return (np.tanh(z[:, None]*self.slopes[which])*self.weights[which]).sum(-1)/self.scale[which]

    def pair(self, z, k, unrelated=False):
        i, j = PAIRS[k]
        a, b = (5+2*k, 6+2*k) if unrelated else (i, j)
        return self.scalar(z[:, i], a)*self.scalar(z[:, j], b)

    def observe(self, z, scenario, noise):
        additive = .5*z+.1*(z**3-3*z)/np.sqrt(6)
        missing = scenario.get('missing_factor')
        if missing is not None:
            additive[:, missing] = 0
        x = additive @ self.additive
        interaction = np.zeros_like(x)
        if scenario['strength']:
            for k in np.flatnonzero(self.observed):
                if missing is None or missing not in PAIRS[k]:
                    interaction += self.pair(z, k, scenario.get('unrelated', False))[:, None]*self.interaction[k]
        return x+scenario['strength']*interaction+scenario['noise']*noise

    def targets(self, z, scenario):
        return np.column_stack([self.pair(z, k, scenario.get('unrelated', False)) for k in range(10)])


def products(q):
    return torch.stack([q[:, i]*q[:, j] for i, j in PAIRS], -1)


class CoordinateNet(nn.Module):
    def __init__(self, width, outputs):
        super().__init__()
        self.w = nn.Parameter(torch.randn(5, width)*.3)
        self.b = nn.Parameter(torch.randn(5, width)*.1)
        self.v = nn.Parameter(torch.randn(5, width, outputs)/np.sqrt(width))
        self.c = nn.Parameter(torch.zeros(5, outputs))

    def forward(self, u):
        h = torch.tanh(u[:, :, None]*self.w+self.b)
        return torch.einsum('ndh,dho->ndo', h, self.v)+self.c


class PairNet(nn.Module):
    """Ten independent bivariate functions; no endpoint parameters are shared."""
    def __init__(self, width):
        super().__init__()
        self.w = nn.Parameter(torch.randn(10, 2, width)*.3)
        self.b = nn.Parameter(torch.randn(10, width)*.1)
        self.v = nn.Parameter(torch.randn(10, width)/np.sqrt(width))
        self.c = nn.Parameter(torch.zeros(10))

    def forward(self, u):
        pairs = torch.stack([u[:, [i,j]] for i,j in PAIRS], 1)
        return (torch.tanh(torch.einsum('npi,pih->nph', pairs, self.w)+self.b)*self.v).sum(-1)+self.c


class PredictionHead(nn.Module):
    def __init__(self, cfg, kind, outputs):
        super().__init__()
        self.kind = kind
        self.additive = CoordinateNet(cfg['scalar_width'], outputs)
        self.head = CoordinateNet(cfg['scalar_width'], 1) if kind=='shared' else nn.Sequential(
            nn.Linear(5, cfg['generic_width']), nn.Tanh(),
            nn.Linear(cfg['generic_width'], cfg['head_width']))
        if kind=='pair':self.head = PairNet(cfg['scalar_width'])
        self.decoder = nn.Linear(cfg['head_width'], outputs)

    def raw(self, u):
        return self.head(u).squeeze(-1) if self.kind=='shared' else self.head(u)

    def features(self, u, reference):
        q, ref = self.raw(u), self.raw(reference)
        q = (q-ref.mean(0))/torch.sqrt(ref.var(0, unbiased=False)+1e-6)
        return products(q) if self.kind=='shared' else q

    def forward(self, u, reference):
        h = self.features(u, reference)
        return self.additive(u).sum(1)+self.decoder(h), h


def fit_neural(u, views, x, val, reference, cfg, seed, kind, objective, device):
    """No factors, pair graph, true functions, downstream targets or test inputs."""
    torch.manual_seed(seed % (2**63-1))
    model = PredictionHead(cfg, kind, x.shape[1]).to(device)
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    u, views, x = tensor(u), tensor(views), tensor(x)
    vu, vv, vx = map(tensor, val)
    ref = tensor(reference[:1024])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    generator = torch.Generator(device=device).manual_seed(seed % (2**63-1))
    best, state, history = float('inf'), None, []
    def loss(a, b, target):
        pred, h = model(a, ref)
        rec = (pred-target).square().mean()
        align = (h-model.features(b, ref)).square().mean()
        total = rec if objective=='prediction' else align if objective=='alignment' else rec+cfg['alignment_weight']*align
        return total, rec, align
    for step in range(1, cfg['steps']+1):
        ids = torch.randint(len(u), (cfg['batch'],), generator=generator, device=device)
        total, _, _ = loss(u[ids], views[ids], x[ids])
        if not torch.isfinite(total):
            raise FloatingPointError('Nonfinite head objective')
        optimizer.zero_grad();total.backward();optimizer.step()
        if step % cfg['validation_every']==0 or step==cfg['steps']:
            with torch.no_grad():
                total, rec, align = loss(vu, vv, vx)
            score = float(total)
            history.append(dict(step=step, validation=score, reconstruction=float(rec), alignment=float(align)))
            if score<best:
                best = score;state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state);model.eval()
    with torch.no_grad():
        final_ref = tensor(reference)
        raw = model.raw(final_ref)
        mean, scale = raw.mean(0), torch.sqrt(raw.var(0, unbiased=False)+1e-6)
    return model, dict(history=history, mean=mean.cpu().numpy(), scale=scale.cpu().numpy(),
        training_reference=reference[:1024], kind=kind, objective=objective)


@torch.no_grad()
def neural_features(model, state, u):
    device = next(model.parameters()).device
    values = []
    for a in np.array_split(u, max(1, (len(u)+2047)//2048)):
        q = model.raw(torch.as_tensor(a, dtype=torch.float32, device=device)).cpu().numpy()
        q = (q-state['mean'])/state['scale']
        values.append(np.column_stack([q[:,i]*q[:,j] for i,j in PAIRS]) if state['kind']=='shared' else q)
    return np.concatenate(values).astype(float)


def fixed_univariates(u, bank, seed):
    if bank=='tanh':
        return np.tanh(u[:, :, None]*np.array([.5, 1., 2., 4.]))
    if bank=='hermite':
        return np.stack((u, (u*u-1)/np.sqrt(2), (u**3-3*u)/np.sqrt(6)), -1)
    if bank=='spline':
        knots = np.array([-3., -1.5, -.5, 0., .5, 1.5, 3.])
        return CubicSpline(knots, np.eye(7)[:, :4], bc_type='natural')(np.clip(u, -3, 3))
    r = rng(seed, 'fixed_random_features')
    return np.tanh(u[:, :, None]*r.uniform(.25, 4., (5, 4))+r.normal(size=(5, 4)))


def dictionary(u, bank, seed, normal=None):
    q = fixed_univariates(u, bank, seed)
    if normal is None:
        normal = (q.mean(0), np.maximum(q.std(0), 1e-6))
    q = (q-normal[0])/normal[1]
    f = np.concatenate([(q[:,i,:,None]*q[:,j,None,:]).reshape(len(u), -1) for i,j in PAIRS], 1)
    return f, q.reshape(len(u), -1), normal


def whitening(x, cutoff=1e-8):
    mean = x.mean(0);c = (x-mean).T @ (x-mean)/len(x)
    eig, v = eigh(c);keep = eig>cutoff*max(eig[-1], 1e-30)
    if not keep.any():
        raise ValueError('No supported covariance directions')
    return mean, v[:,keep]/np.sqrt(eig[keep]), eig


def compress(f, additive, x, width, cutoff):
    """Strong fixed bank: residualized reduced-rank observation regression."""
    a = np.column_stack((np.ones(len(additive)), additive))
    target = x-a @ np.linalg.lstsq(a, x, rcond=cutoff)[0]
    mean, w, eig = whitening(f, cutoff)
    cross = ((f-mean)@w).T @ target/len(f)
    left, singular, _ = np.linalg.svd(cross, full_matrices=False)
    if left.shape[1]<width:
        raise ValueError('Fixed bank cannot provide requested width')
    return w @ left[:,:width], dict(eigenvalues=eig, singular_values=singular)


def downstream(feature, data, y, cfg, noise, normalize=True):
    ref = feature(data['reference'])
    if normalize:
        mean, w, eig = whitening(ref, cfg['covariance_cutoff'])
    else:
        mean, w, eig = np.zeros(ref.shape[1]), np.eye(ref.shape[1]), np.linalg.eigvalsh(np.cov(ref,rowvar=False))
    x = {k:(feature(data[k])-mean)@w for k in ['label_train','label_validation','test']}
    test = np.column_stack((np.ones(len(x['test'])), x['test']))
    gram, cross, second = test.T@test/len(test), test.T@y['test']/len(test), (y['test']**2).mean(0)
    results = np.empty((len(cfg['budgets']),cfg['noise_repetitions'],y['test'].shape[1],4))
    for i,n in enumerate(cfg['budgets']):
        for rep in range(1 if n==cfg['approximation_n'] else cfg['noise_repetitions']):
            # The largest budget is an unnoised finite-sample approximation diagnostic.
            yy=y['label_train'][:n]+(noise[rep][0][:n] if n!=cfg['approximation_n'] else 0)
            vy=y['label_validation'][:n]+(noise[rep][1][:n] if n!=cfg['approximation_n'] else 0)
            beta,norm,ridge,mult=capped_ridge(x['label_train'][:n],yy,x['label_validation'][:n],vy,cfg['ridge_grid'],cfg['norm_bound'])
            results[i,rep]=np.column_stack((error_from_moments(beta,gram,cross,second),norm,ridge,mult))
        if n==cfg['approximation_n']:
            results[i,1:]=results[i,0]
    return results, dict(mean=mean,whitening=w,eigenvalues=eig,rank=w.shape[1],width=ref.shape[1])


def fit_shared_moments(u, x, seed, cutoff=1e-8):
    """Cross-fitted endpoint moments, using all pairs and no graph labels."""
    q = fixed_univariates(u, 'tanh', seed)
    transforms=[];blocks=[]
    for i in range(5):
        mean,w,eig=whitening(q[:,i],cutoff)
        if w.shape[1]!=4:
            raise ValueError('Endpoint dictionary lost rank')
        transforms.append((mean,w));blocks.append((q[:,i]-mean)@w)
    b=np.stack(blocks,1)
    a=np.column_stack((np.ones(len(u)),u,b.reshape(len(u),-1)))
    residual=np.empty_like(x);halves=np.array_split(np.arange(len(u)),2)
    for test,fit in (halves,halves[::-1]):
        residual[test]=x[test]-a[test]@np.linalg.lstsq(a[fit],x[fit],rcond=cutoff)[0]
    grams=np.zeros((5,4,4))
    for i,j in PAIRS:
        c=(residual.T@(b[:,i,:,None]*b[:,j,None,:]).reshape(len(u),16)/len(u)).reshape(x.shape[1],4,4)
        grams[i]+=np.einsum('pab,pcb->ac',c,c)
        grams[j]+=np.einsum('pab,pac->bc',c,c)
    eigen=[np.linalg.eigh(g) for g in grams]
    coefficients=np.stack([v[:,-1] for e,v in eigen])
    return dict(means=np.stack([m for m,w in transforms]),whitenings=np.stack([w for m,w in transforms]),
                coefficients=coefficients,eigenvalues=np.stack([e for e,v in eigen]))


def moment_features(u,state,seed):
    b=fixed_univariates(u,'tanh',seed)-state['means']
    q=np.einsum('ndr,drs,ds->nd',b,state['whitenings'],state['coefficients'])
    return np.column_stack([q[:,i]*q[:,j] for i,j in PAIRS])
