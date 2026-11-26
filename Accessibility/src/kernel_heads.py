"""Compact reusable RKHS expansions fitted only to observation prediction."""
import numpy as np
import torch
from scipy.spatial.distance import cdist
from .reusable import PAIRS, CoordinateNet, products, rng
from .diagnostic_decoders import kernel_features, ridge_predict


def select_centers(u, count=16):
    """Deterministic marginal quantiles of the unlabeled fit split."""
    centers = np.quantile(u, (np.arange(count)+.5)/count, axis=0).T
    distance = np.abs(centers[:, :, None]-centers[:, None, :])
    bandwidth = np.array([max(float(np.median(d[d > 0])), 1e-3) if np.any(d > 0) else 1.
                          for d in distance])
    return centers, bandwidth


def univariate_kernels(u, centers, bandwidth, kind):
    distance = np.abs(u[:, :, None]-centers[None])/bandwidth[None, :, None]
    if kind == 'rbf':
        return np.exp(-.5*distance**2)
    if kind != 'matern':
        raise ValueError(kind)
    distance *= np.sqrt(3)
    return (1+distance)*np.exp(-distance)


class KernelHead(torch.nn.Module):
    def __init__(self, count, outputs, width):
        super().__init__()
        self.coefficients = torch.nn.Parameter(torch.randn(5, count)/np.sqrt(count))
        self.additive = CoordinateNet(width, outputs)
        self.decoder = torch.nn.Linear(10, outputs)

    def raw(self, basis):
        return (basis*self.coefficients).sum(-1)

    def forward(self, u, basis, reference):
        ref = self.raw(reference)
        q = (self.raw(basis)-ref.mean(0))/torch.sqrt(ref.var(0, unbiased=False)+1e-6)
        return self.additive(u).sum(1)+self.decoder(products(q))


def fit_kernel(data, observations, cfg, seed, kind, device):
    centers, bandwidth = select_centers(data['fit'])
    basis = {key: univariate_kernels(data[key], centers, bandwidth, kind)
             for key in ['fit', 'validation', 'reference']}
    torch.manual_seed(seed)
    model = KernelHead(centers.shape[1], observations['fit'].shape[1], cfg['scalar_width']).to(device)
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    u, target = tensor(data['fit']), tensor(observations['fit'])
    val, vtarget = tensor(data['validation']), tensor(observations['validation'])
    train_basis, validation_basis = tensor(basis['fit']), tensor(basis['validation'])
    reference = tensor(basis['reference'][:1024])
    generator = torch.Generator(device=device).manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    best, state, history = np.inf, None, []
    for step in range(1, cfg['steps']+1):
        ids = torch.randint(len(u), (cfg['batch'],), generator=generator, device=device)
        loss = (model(u[ids], train_basis[ids], reference)-target[ids]).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite kernel observation-prediction loss')
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % cfg['validation_every'] == 0 or step == cfg['steps']:
            with torch.no_grad():
                score = float((model(val, validation_basis, reference)-vtarget).square().mean())
            history.append(dict(step=step, observation_validation_mse=score))
            if score < best:
                best = score
                state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(state)
    coefficients = state['coefficients'].numpy()
    q = np.sum(basis['reference']*coefficients, axis=-1)
    return dict(centers=centers, bandwidth=bandwidth, coefficients=coefficients,
                mean=q.mean(0), scale=np.sqrt(q.var(0)+1e-6), kind=kind,
                history=history, weights=state, width=10, parameters=sum(p.numel() for p in model.parameters()),
                feature_parameters=coefficients.size, targets_used=False, center_split='unlabeled fit')


def kernel_univariates(u, state):
    q = (univariate_kernels(u, state['centers'], state['bandwidth'], state['kind'])*state['coefficients']).sum(-1)
    return (q-state['mean'])/state['scale']


def kernel_pair_features(u, state):
    q = kernel_univariates(u, state)
    return np.column_stack([q[:, i]*q[:, j] for i, j in PAIRS])


def random_kernel_state(data, seed, kind):
    centers, bandwidth = select_centers(data['fit'])
    coefficients = rng(seed, 'random_kernel_'+kind).normal(size=centers.shape)
    q = (univariate_kernels(data['reference'], centers, bandwidth, kind)*coefficients).sum(-1)
    return dict(centers=centers, bandwidth=bandwidth, coefficients=coefficients,
                mean=q.mean(0), scale=np.sqrt(q.var(0)+1e-6), kind=kind,
                width=10, targets_used=False, center_split='unlabeled fit')


def kernel_reference(data, targets, cfg, seed, max_centers=512):
    """Unconstrained supervised KRR reference; cache unlabeled algebra across noise draws."""
    noise = []
    for repetition in range(cfg['noise_repetitions']):
        generator = rng(seed, f'downstream_noise_{repetition}')
        noise.append([generator.normal(scale=np.sqrt(cfg['label_noise_variance']), size=targets['label_train'].shape)
                      for _ in range(2)])
    result = np.empty((len(cfg['budgets']), cfg['noise_repetitions'], targets['test'].shape[1]))
    selection = []
    for k, n in enumerate(cfg['budgets']):
        generator = rng(seed, f'kernel_reference_{n}')
        x, val = data['label_train'][:n], data['label_validation'][:n]
        centers = x[generator.choice(n, min(n, max_centers), replace=False)]
        distances = cdist(centers[:256], centers[:256])
        bandwidth = max(float(np.median(distances[distances > 0])), 1e-3)
        repetitions = 1 if n == cfg['approximation_n'] else cfg['noise_repetitions']
        best = np.full(repetitions, np.inf)
        selected = [{} for _ in range(repetitions)]
        for multiplier in (.5, 1., 2.):
            gram = kernel_features(centers, centers, bandwidth*multiplier)
            eigenvalues, vectors = np.linalg.eigh(gram)
            keep = eigenvalues > max(eigenvalues[-1]*1e-10, 1e-12)
            transform = vectors[:, keep]/np.sqrt(eigenvalues[keep])
            features = [kernel_features(a, centers, bandwidth*multiplier)@transform for a in (x, val, data['test'])]
            for rep in range(repetitions):
                train_y, val_y = targets['label_train'][:n], targets['label_validation'][:n]
                if n != cfg['approximation_n']:
                    train_y, val_y = train_y+noise[rep][0][:n], val_y+noise[rep][1][:n]
                prediction, state = ridge_predict(features[0], train_y, features[1], val_y, features[2])
                score = float(state['validation_mse'].mean())
                if score < best[rep]:
                    best[rep] = score
                    result[k, rep] = np.mean((prediction-targets['test'])**2, axis=0)
                    selected[rep] = dict(bandwidth=bandwidth*multiplier, penalty=state['penalty'])
        if n == cfg['approximation_n']:
            result[k, 1:] = result[k, 0]
        selection.append(dict(budget=n, centers=len(centers), exact_kernel_span=n <= max_centers, selected=selected))
    return result, selection
