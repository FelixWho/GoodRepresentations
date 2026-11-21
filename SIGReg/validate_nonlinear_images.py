"""Independent score check and exact image-coordinate accessibility diagnostic."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from nonlinear_images import BlobImages, ImageConfig, ImageEncoder, unit_directions
from sigreg_full_matrix import empirical_sigreg, torch_quadrature


def inverse_render(images, dataset):
    """Invert neighboring Gaussian-patch pixel ratios; no learned decoder."""
    patch=images.double().reshape(-1,4,8,4,8).permute(0,1,3,2,4).reshape(-1,16,8,8)
    cx=3.5+.85**2*(patch[:,:,3,4].log()-patch[:,:,3,3].log())
    cy=3.5+.85**2*(patch[:,:,4,3].log()-patch[:,:,3,3].log())
    bounded=(torch.stack([cx,cy],-1)-3.5)/2
    if torch.any(bounded.abs()>=1):
        raise ValueError('Finite pixel precision reached a non-invertible tanh endpoint')
    ordered=(2*torch.atanh(bounded)).reshape(-1,32)
    return ordered[:,torch.argsort(dataset.order)].numpy()


def independent_numpy_score(z,a):
    t=np.linspace(0,3,17)
    weight=np.full(17,2*3/16)
    weight[[0,-1]]/=2
    weight*=np.exp(-t*t/2)
    projected=np.einsum('vnd,dk->vnk',z,a)
    cf=np.exp(1j*projected[:,:,:,None]*t).mean(axis=1)
    error=np.abs(cf-np.exp(-t*t/2))**2
    regularizer=z.shape[1]*(error@weight).mean()
    alignment=np.mean((z[0]-z[1])**2)/4
    return dict(alignment=float(alignment),regularizer=float(regularizer),
                objective=float(alignment+.05/.95*regularizer))


def validate(root):
    torch.set_num_threads(1)
    outcomes=[]
    for seed in [1,2,3]:
        data=BlobImages(ImageConfig())
        images,x,s=data.sample(4096,torch.Generator().manual_seed(71000+seed))
        recovered=inverse_render(images[0],data)
        residual=(recovered-x[0].double().numpy())**2
        pred=recovered*data.rho.double().numpy()**.5
        shared_error=np.mean((pred-s.double().numpy())**2,axis=0)
        outcomes.append(dict(seed=seed,sample_count=4096,
                             recovered_view_coordinate_mse=float(residual.mean()),
                             original_image_shared_bayes_mse_strong=float(shared_error[:16].mean()),
                             original_image_shared_bayes_mse_weak=float(shared_error[16:].mean())))
    scores=[]
    for method in ['random','reference']:
        for seed in [1,2,3]:
            folder=root/f'{method}_seed{seed}'
            if not (folder/'result.json').exists():
                continue
            saved=json.loads((folder/'result.json').read_text())
            config=ImageConfig(**saved['config'])
            dataset=BlobImages(config)
            model=ImageEncoder(config.d)
            model.load_state_dict(torch.load(folder/'final.pt',weights_only=True))
            rng=torch.Generator().manual_seed(81000+seed)
            a=unit_directions(config.d,64,torch.Generator().manual_seed(82000+seed))
            images,_,_=dataset.sample(config.batch,rng)
            with torch.no_grad():
                z=model(images.flatten(0,1)).reshape(2,config.batch,config.d)
                quad=torch_quadrature(config.batch,torch.device('cpu'),torch.float32)
                implementation=float(empirical_sigreg(z,a,quad))
            independent=independent_numpy_score(z.double().numpy(),a.double().numpy())
            relative=abs(independent['regularizer']-implementation)/max(1,abs(implementation))
            if relative>2e-6:
                raise AssertionError((method,seed,relative))
            scores.append(dict(method=method,seed=seed,independent=independent,
                               torch_regularizer=implementation,relative_error=relative))
    return dict(renderer_checks=outcomes,score_checks=scores,
                note='Pixels are floating point, not quantized to 8-bit; no additional representation noise.',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=Path('SIGReg/results/nonlinear_images_20261101'))
    a=p.parse_args()
    result=validate(a.directory)
    (a.directory/'independent_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
