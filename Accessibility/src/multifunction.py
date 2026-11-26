"""Finite-basis function-space recovery and evaluator-owned Gaussian worlds."""
from itertools import combinations
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import roots_hermitenorm
from .reusable import PAIRS, rng

FAMILIES = ('fourier', 'spline', 'rational', 'smooth')
CONDITIONS = ('well', 'ill', 'rankdef', 'disconnected', 'approx_01', 'approx_03')


def family_bank(x, family, frequencies, shifts):
    if family == 'spline':
        knots = np.linspace(-4, 4, 9)
        return CubicSpline(knots, np.eye(9)[:, :8], bc_type='natural')(np.clip(x, -4, 4))
    v = x[..., None]*frequencies+shifts
    if family == 'fourier':
        return np.sin(v)
    if family == 'rational':
        return v/np.sqrt(1+v*v)
    if family == 'smooth':
        return np.sin(v)*np.exp(-.08*v*v)+.3*np.tanh(v)
    raise ValueError(family)


def orthonormal(values, weights, count=None):
    mean = weights@values
    centered = values-mean
    eigenvalues, vectors = np.linalg.eigh(centered.T@(weights[:, None]*centered))
    keep = eigenvalues > max(eigenvalues[-1]*1e-10, 1e-12)
    if count is not None and keep.sum() < count:
        raise ValueError('Univariate function bank has insufficient rank')
    transform = vectors[:, keep]/np.sqrt(eigenvalues[keep])
    return mean, transform


def tensor_features(q):
    return np.concatenate([(q[:, i, :, None]*q[:, j, None, :]).reshape(len(q), -1)
                           for i, j in PAIRS], axis=1)


class MultiWorld:
    """Oracle coordinates are supplied; hidden functions, graph and coefficients are not."""
    def __init__(self, seed, rank, condition='well'):
        self.seed, self.rank, self.condition = seed, rank, condition
        self.family = FAMILIES[seed % len(FAMILIES)]
        generator = rng(seed, 'multifunction_world')
        self.frequency = generator.uniform(.3, 2., (5, 8))
        self.shift = generator.uniform(-2, 2, (5, 8))
        self.weights = generator.normal(size=(5, 8, 2*rank))
        nodes, weights = np.polynomial.hermite.hermgauss(256)
        nodes, weights = nodes*np.sqrt(2), weights/np.sqrt(np.pi)
        self.normalization = [orthonormal(self.raw(nodes, i), weights, 2*rank) for i in range(5)]
        cycle = generator.permutation(5)
        edges = {tuple(sorted((cycle[k], cycle[(k+1) % 5]))) for k in range(5)}
        self.observed = np.array([pair in edges for pair in PAIRS])
        self.reserved_unseen = ~self.observed.copy()
        if condition == 'disconnected':
            subsets = [s for s in combinations(np.flatnonzero(self.observed), 3)
                       if len({i for k in s for i in PAIRS[k]}) == 5]
            selected = subsets[seed % len(subsets)]
            self.observed = np.array([k in selected for k in range(10)])
        orientations = [np.linalg.qr(generator.normal(size=(rank, rank)))[0] for _ in range(5)]
        singular = np.ones(rank)
        if rank > 1 and condition in ('ill', 'rankdef'):
            singular[-1] = .1 if condition == 'ill' else 0.
        self.coefficients = np.zeros((10, 16, rank, rank))
        for k, (i, j) in enumerate(PAIRS):
            output = generator.normal(size=16)
            output /= np.linalg.norm(output)
            matrix = orientations[i]@np.diag(singular)@orientations[j].T
            if rank == 1 and condition in ('ill', 'rankdef') and 0 in (i, j):
                matrix *= .1 if condition == 'ill' else 0.
            if self.observed[k]:
                self.coefficients[k] = output[:, None, None]*matrix
        self.coefficients *= np.sqrt(5/np.sum(self.coefficients**2))
        self.observed &= np.sum(self.coefficients**2, axis=(1, 2, 3)) > 1e-20
        self.epsilon = {'approx_01': .1, 'approx_03': .3}.get(condition, 0.)
        self.edge_rotations = np.stack([np.linalg.qr(generator.normal(size=(rank, rank)))[0]
                                       for _ in range(20)]).reshape(10, 2, rank, rank)
        self.additive = generator.normal(size=(5, 16))/np.sqrt(5)

    def raw(self, z, i):
        return family_bank(z, self.family, self.frequency[i], self.shift[i])@self.weights[i]

    def functions(self, z):
        return np.stack([(self.raw(z[:, i], i)-mean)@transform
                         for i, (mean, transform) in enumerate(self.normalization)], axis=1)

    def observe(self, z):
        q = self.functions(z)
        x = (.5*z+.1*(z**3-3*z))@self.additive
        for k, (i, j) in enumerate(PAIRS):
            if self.observed[k]:
                left = q[:, i, :self.rank]+self.epsilon*q[:, i, self.rank:]@self.edge_rotations[k, 0]
                right = q[:, j, :self.rank]+self.epsilon*q[:, j, self.rank:]@self.edge_rotations[k, 1]
                x += np.einsum('na,cab,nb->nc', left, self.coefficients[k], right)/(1+self.epsilon**2)
        return x

    def targets(self, z):
        return tensor_features(self.functions(z)[:, :, :self.rank])

    def sample(self, n, name):
        generator = rng(self.seed, 'multifunction_'+name)
        z = generator.normal(size=(n, 5))
        return self.observe(z)+.05*generator.normal(size=(n, 16)), z

    def coverage(self):
        gram = np.zeros((5, self.rank, self.rank))
        for k, (i, j) in enumerate(PAIRS):
            b = self.coefficients[k]/(1+self.epsilon**2)
            gram[i] += np.einsum('cab,cdb->ad', b, b)
            gram[j] += np.einsum('cab,cad->bd', b, b)
        return gram

    def metadata(self):
        return dict(seed=self.seed, rank=self.rank, family=self.family, condition=self.condition,
                    observed=self.observed, reserved_unseen=self.reserved_unseen,
                    coefficients=self.coefficients, epsilon=self.epsilon,
                    coverage_eigenvalues=np.linalg.eigvalsh(self.coverage()),
                    interaction_energy=float(np.sum(self.coefficients**2)),
                    supplied_to_learner=['oracle coordinates', 'rank'],
                    rank_one_ill_condition='Weak incident signal; a scalar coverage matrix has condition number one.')


def flexible_bank(u, family='combined'):
    if family == 'fourier':
        return np.stack([np.sin(u), np.cos(u), np.sin(2*u), np.cos(2*u)], axis=-1)
    if family == 'rational':
        return np.stack([(u+s)/np.sqrt(1+(u+s)**2) for s in [-1., 0., 1., 2.]], axis=-1)
    if family == 'spline':
        return family_bank(u, 'spline', None, None)[..., :4]
    if family == 'smooth':
        return np.stack([np.tanh(u+s) for s in [-1.5, -.5, .5, 1.5]], axis=-1)
    return np.concatenate([flexible_bank(u, family) for family in ('fourier', 'rational', 'spline')], axis=-1)


def fit_spectral(u, observations, rank):
    """Cross-fitted ANOVA moments in a fixed 12-function bank; no hidden world inputs."""
    raw = flexible_bank(u)
    normalizations = []
    for i in range(5):
        mean = raw[:, i].mean(0)
        centered = raw[:, i]-mean
        values, vectors = np.linalg.eigh(centered.T@centered/len(u))
        # Keep a common bank size when a finite fit split undersamples spline tails.
        normalizations.append((mean, vectors/np.sqrt(np.maximum(values, values[-1]*1e-6))))
    b = np.stack([(raw[:, i]-mean)@transform for i, (mean, transform) in enumerate(normalizations)], axis=1)
    additive = np.column_stack([np.ones(len(u)), u, u*u, u**3, b.reshape(len(u), -1)])
    residual = np.empty_like(observations)
    halves = np.array_split(np.arange(len(u)), 2)
    for test, fit in (halves, halves[::-1]):
        residual[test] = observations[test]-additive[test]@np.linalg.lstsq(additive[fit], observations[fit], rcond=1e-8)[0]
    grams = np.zeros((5, b.shape[2], b.shape[2]))
    independent = []
    for i, j in PAIRS:
        pairs = (b[:, i, :, None]*b[:, j, None, :]).reshape(len(u), -1)
        cross = (residual.T@pairs/len(u)).reshape(observations.shape[1], b.shape[2], b.shape[2])
        grams[i] += np.einsum('pab,pcb->ac', cross, cross)
        grams[j] += np.einsum('pab,pac->bc', cross, cross)
        left, _, _ = np.linalg.svd(cross.reshape(observations.shape[1], -1).T, full_matrices=False)
        independent.append(left[:, :rank*rank])
    values, vectors = np.linalg.eigh(grams)
    return dict(means=np.stack([m for m, w in normalizations]),
                whitenings=np.stack([w for m, w in normalizations]),
                coefficients=vectors[:, :, -rank:], eigenvalues=values,
                independent=np.stack(independent))


def spectral_univariates(u, state):
    b = np.einsum('ndk,dkl->ndl', flexible_bank(u)-state['means'], state['whitenings'])
    return np.einsum('ndk,dkr->ndr', b, state['coefficients'])


def independent_features(u, state):
    b = np.einsum('ndk,dkl->ndl', flexible_bank(u)-state['means'], state['whitenings'])
    return np.concatenate([(b[:, i, :, None]*b[:, j, None, :]).reshape(len(u), -1)@projection
                           for (i, j), projection in zip(PAIRS, state['independent'])], axis=1)


def population_diagnostics(world, state, order=256):
    """Population projection calculation by quadrature, never a finite-label loss bound."""
    nodes, weights = roots_hermitenorm(order)
    weights /= np.sqrt(2*np.pi)
    z = np.repeat(nodes[:, None], 5, axis=1)
    truth = world.functions(z)
    raw = spectral_univariates(z, state)
    q = []
    dictionary_error = []
    for i in range(5):
        mean, transform = orthonormal(raw[:, i], weights, world.rank)
        q.append((raw[:, i]-mean)@transform)
        bank = flexible_bank(z)[:, i]
        mean, transform = orthonormal(bank, weights)
        cross = truth[:, i, :world.rank].T@(weights[:, None]*((bank-mean)@transform))
        dictionary_error.append(float(max(0., 1-np.linalg.eigvalsh(cross@cross.T)[0])))
    cross = [truth[:, i].T@(weights[:, None]*q[i]) for i in range(5)]
    projected = [c[:world.rank]@c[:world.rank].T for c in cross]
    gamma = np.linalg.eigvalsh(world.coverage())[:, 0]
    risk, bounds, loss = [], [], 0.
    for k, (i, j) in enumerate(PAIRS):
        if world.observed[k]:
            ci = cross[i][:world.rank]+world.epsilon*world.edge_rotations[k, 0].T@cross[i][world.rank:]
            cj = cross[j][:world.rank]+world.epsilon*world.edge_rotations[k, 1].T@cross[j][world.rank:]
            capture = np.einsum('ar,cab,bs->crs', ci, world.coefficients[k], cj)/(1+world.epsilon**2)
            loss += max(0., float(np.sum(world.coefficients[k]**2)-np.sum(capture**2)))
        risk.append(float(np.clip(1-np.linalg.eigvalsh(projected[i])[0]*np.linalg.eigvalsh(projected[j])[0], 0, 1)))
    eta_squared = float(np.sum(world.coefficients**2)*(2*world.epsilon**2+world.epsilon**4)/(1+world.epsilon**2)**2)
    for k, (i, j) in enumerate(PAIRS):
        bounds.append(min(1., (np.sqrt(loss)+np.sqrt(eta_squared))**2/min(gamma[i], gamma[j]))
                      if not world.observed[k] and min(gamma[i], gamma[j]) > 1e-10 else None)
    return dict(quadrature_order=order, gamma=gamma, dictionary_worst_direction_error=dictionary_error,
                subspace_worst_direction_error=[float(np.clip(1-np.linalg.eigvalsh(p)[0], 0, 1)) for p in projected],
                worst_target_risk=risk, bound=bounds, population_projection_loss=loss,
                misspecification_eta_squared=eta_squared,
                truth_mean_max_abs=float(np.max(np.abs(np.einsum('n,ndr->dr', weights, truth)))),
                truth_gram_max_abs_error=float(np.max(np.abs(np.einsum('n,ndr,nds->drs', weights, truth, truth)-np.eye(2*world.rank)))),
                scope='Numerical Gaussian-quadrature population projection with exact additive branch; no finite-label guarantee or certified integration error.')
