"""Independent worlds and diagnostic maps; learners never receive the hidden graph."""
from itertools import combinations
import numpy as np
import torch
from scipy.special import erf, ndtri
from .campaign_world import ReuseWorld, random
from .common import save
from .models import encode
from .reusable import PAIRS, PredictionHead, fixed_univariates


class ConfirmationWorld(ReuseWorld):
    def __init__(self, seed, cfg, condition='shared'):
        r = random(seed, 'confirmation_world')
        self.family_mix = r.dirichlet(np.ones(3))
        super().__init__(seed, cfg['families'][seed % len(cfg['families'])],
                         unrelated=condition=='unrelated',
                         noise=r.uniform(*cfg['noise_range']),
                         strength=r.uniform(*cfg['strength_range']))
        self.condition = condition
        self.reserved_unseen = ~self.observed.copy()
        self.coefficients = r.uniform(*cfg['coefficient_range'], 10) * r.choice([-1., 1.], 10)
        self.mixing = np.linalg.qr(r.normal(size=(16, 15)))[0]
        incident = np.array([0 in pair for pair in PAIRS])
        if condition=='weak':
            self.coefficients[incident] *= .2
        elif condition=='isolated':
            self.observed[incident] = False
        elif condition=='strong':
            self.strength *= 2
        elif condition=='disconnected':
            subsets = [edges for edges in combinations(np.flatnonzero(self.observed),3)
                       if len({i for k in edges for i in PAIRS[k]})==5]
            edges = subsets[r.integers(len(subsets))]
            self.observed = np.array([k in edges for k in range(10)])

    def raw_scalar(self, x):
        if self.family!='mixed':
            return super().raw_scalar(x)
        a, b, c = self.family_mix
        return a*np.tanh(x) + b*erf(x/np.sqrt(2)) + c*x/np.sqrt(1+x*x)

    def observe(self, z, scenario=None, noise=None):
        spec = scenario or {}
        additive = (z+self.cubic*z**3)/np.sqrt(1+6*self.cubic+15*self.cubic**2)
        pairs = np.zeros((len(z), 10))
        for k in np.flatnonzero(self.observed):
            pairs[:, k] = self.coefficients[k]*self.pair(z, k, spec.get('unrelated', self.unrelated))
        x = np.column_stack((additive, spec.get('strength', self.strength)*pairs)) @ self.mixing.T
        return x if noise is None else x+spec.get('noise', self.noise)*noise

    def metadata(self):
        return dict(seed=self.seed, family=self.family, family_mix=self.family_mix,
                    condition=self.condition, observed=self.observed, reserved_unseen=self.reserved_unseen,
                    slopes=self.slopes, weights=self.weights, scale=self.scale, coefficients=self.coefficients,
                    cubic=self.cubic, mixing=self.mixing, noise=self.noise, strength=self.strength,
                    absent_edges='Only listed pair terms enter a dense linear observation mixing.')


def percentile_transform(reference):
    reference = np.sort(reference, axis=0)
    probabilities = (np.arange(len(reference))+.5)/len(reference)

    def transform(x):
        return np.column_stack([ndtri(np.interp(x[:, i], reference[:, i], probabilities))
                                for i in range(x.shape[1])])
    return transform


def oracle_maps(out, encoder, normalize, world, cfg, seed, device):
    """Supervised diagnosis only; disjoint map-fit/validation and head/test examples."""
    data = [world.sample(cfg[k], 'oracle_map_'+k) for k in ['fit_n','validation_n']]
    u, v = [normalize(encode(encoder, x[0])) for x, z in data]
    z, vz = [z[0] for x, z in data]
    left, _, right = np.linalg.svd(u.T @ z)
    rotation = left @ right
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'rotation.npz', rotation=rotation)
    torch.manual_seed(seed)
    width = cfg['width']
    model = torch.nn.Sequential(torch.nn.Linear(5,width), torch.nn.Tanh(),
                                torch.nn.Linear(width,width), torch.nn.Tanh(), torch.nn.Linear(width,5)).to(device)
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    tu, tz, tv, tvz = map(tensor, (u,z,v,vz))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    generator = torch.Generator(device=device).manual_seed(seed)
    best, state, history = float('inf'), None, []
    for step in range(1,cfg['steps']+1):
        ids = torch.randint(len(u),(256,),generator=generator,device=device)
        loss = (model(tu[ids])-tz[ids]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step%100==0 or step==cfg['steps']:
            with torch.no_grad():
                score = float((model(tv)-tvz).square().mean())
            history.append(dict(step=step, validation_factor_mse=score))
            if score<best:
                best = score
                state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    model.eval()
    torch.save(dict(state=state, width=width),out/'nonlinear.pt')
    save(out/'diagnosis.json',dict(supervised=True, history=history,
         rotation_validation_mse=float(np.mean((v@rotation-vz)**2)), nonlinear_validation_mse=best,
         splits=['oracle_map_fit_n','oracle_map_validation_n']))
    return rotation, model


def theory_diagnostics(case, world, seed):
    """Rank-one population projection formula; never interpreted as a label-risk bound."""
    state = np.load(case/'fixed_states.npz')
    moment = dict(np.load(case/'shared_moments.npz'))
    neural = torch.load(case/'shared_prediction.pt', map_location='cpu', weights_only=False)
    model = PredictionHead(neural['config'], 'shared', 16)
    model.load_state_dict(neural['weights'])
    model.eval()
    coefficient = world.strength*world.coefficients[:,None]*world.mixing[:,5:].T/state['observation_scale']
    base_energy = (coefficient**2).sum(1)*world.observed
    results = {}
    for order in [128,256]:
        nodes, weights = np.polynomial.hermite.hermgauss(order)
        z = np.repeat((np.sqrt(2)*nodes)[:,None],5,axis=1)
        weights /= np.sqrt(np.pi)
        u = (z-state['input_mean'])/state['input_scale']
        bank = fixed_univariates(u,'tanh',seed)-moment['means']
        functions = {'shared_moments':np.einsum('ndr,drs,ds->nd',bank,moment['whitenings'],moment['coefficients'])}
        with torch.no_grad():
            functions['shared_prediction'] = model.raw(torch.tensor(u,dtype=torch.float32)).numpy()
        target = np.column_stack([world.scalar(z[:,i],i) for i in range(5)])
        target -= weights @ target
        target_scale = np.sqrt(weights @ (target*target))
        target /= target_scale
        energy = base_energy*np.array([target_scale[i]**2*target_scale[j]**2 for i,j in PAIRS])
        gamma = np.array([sum(energy[k] for k,p in enumerate(PAIRS) if i in p) for i in range(5)])
        for name,q in functions.items():
            q = q-weights@q
            q /= np.sqrt(weights@(q*q))
            alpha = np.clip((weights@(target*q))**2,0,1)
            risk = np.array([1-alpha[i]*alpha[j] for i,j in PAIRS])
            projection_loss = float(energy@risk)
            bounds = [min(1.,projection_loss/min(gamma[i],gamma[j])) if min(gamma[i],gamma[j])>0 else None
                      for i,j in PAIRS]
            results.setdefault(name,{})[str(order)] = dict(alpha=alpha, population_pair_risk=risk,
                ideal_pair_projection_loss=projection_loss, bound=bounds)
    save(case/'theory.json', dict(gamma=gamma, edge_energy=energy, observed=world.observed,
         reserved_unseen=world.reserved_unseen, estimates=results,
         scope='Independent oracle coordinates; population-centered rank-one functions. L is the optimal '
               'pair-component projection error with an exact additive branch, not training loss. '
               'Finite-label MSE need not satisfy this population approximation bound. Zero gamma has no guarantee.'))
