"""Supervised diagnostic readers; test outcomes never select a reader."""
import numpy as np
import torch
from scipy.spatial.distance import cdist


def ridge_predict(x, y, validation, vy, test, grid=(0.,1e-5,.001,.1,1.,10.)):
    mean, target_mean = x.mean(0), y.mean(0)
    a, b = x-mean, y-target_mean
    eigenvalues, vectors = np.linalg.eigh(a.T@a/len(a))
    cross = vectors.T@a.T@b/len(a)
    best = np.full(y.shape[1],np.inf)
    coefficients = np.zeros((x.shape[1],y.shape[1]))
    selected = np.zeros(y.shape[1])
    for penalty in grid:
        denominator = np.maximum(eigenvalues,0)[:,None]+penalty
        beta = vectors@np.divide(cross,denominator,out=np.zeros_like(cross),where=denominator>1e-10)
        loss = np.mean(((validation-mean)@beta+target_mean-vy)**2,axis=0)
        improve = loss<best
        coefficients[:,improve] = beta[:,improve]
        best[improve], selected[improve] = loss[improve], penalty
    return (test-mean)@coefficients+target_mean, dict(mean=mean,target_mean=target_mean,
           coefficients=coefficients,penalty=selected,validation_mse=best)


def kernel_features(x, centers, bandwidth, kernel='rbf'):
    distance = cdist(x,centers)/bandwidth
    if kernel=='rbf':
        return np.exp(-.5*distance**2)
    distance *= np.sqrt(3)
    return (1+distance)*np.exp(-distance)


def kernel_predict(x,y,validation,vy,test,seed,centers=512,kernel='rbf'):
    generator = np.random.default_rng(seed)
    c = x[generator.choice(len(x),min(centers,len(x)),replace=False)]
    distances = cdist(c[:256],c[:256])
    median = max(float(np.median(distances[distances>0])),1e-3)
    best = np.inf
    for multiplier in [.5,1.,2.]:
        bandwidth = median*multiplier
        gram = kernel_features(c,c,bandwidth,kernel)
        eigenvalues, vectors = np.linalg.eigh(gram)
        keep = eigenvalues>max(eigenvalues[-1]*1e-10,1e-12)
        whitening = vectors[:,keep]/np.sqrt(eigenvalues[keep])
        features = [kernel_features(a,c,bandwidth,kernel)@whitening for a in [x,validation,test]]
        prediction,state = ridge_predict(features[0],y,features[1],vy,features[2])
        score = float(np.mean(state['validation_mse']))
        if score<best:
            best = score
            output = prediction
            saved = dict(state,centers=c,kernel=kernel,bandwidth=bandwidth,whitening=whitening,
                         exact_kernel_span=len(c)==len(x),selection='diagnostic validation only')
    return output,saved


def neural_predict(x,y,validation,vy,test,seed,hidden,steps,device):
    torch.manual_seed(seed)
    layers = []
    for before,after in zip([x.shape[1]]+list(hidden),list(hidden)+[y.shape[1]]):
        layers.extend([torch.nn.Linear(before,after),torch.nn.Tanh()])
    model = torch.nn.Sequential(*layers[:-1]).to(device)
    tensor = lambda a:torch.as_tensor(a,dtype=torch.float32,device=device)
    train, target, val, vtarget = map(tensor,[x,y,validation,vy])
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    generator = torch.Generator(device=device).manual_seed(seed)
    best, state = np.inf, None
    for step in range(1,steps+1):
        ids = torch.randint(len(train),(min(256,len(train)),),generator=generator,device=device)
        loss = (model(train[ids])-target[ids]).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite diagnostic loss')
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step%100==0 or step==steps:
            with torch.no_grad():
                score = float((model(val)-vtarget).square().mean())
            if score<best:
                best = score
                state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    with torch.no_grad():
        prediction = np.concatenate([model(tensor(a)).cpu().numpy() for a in np.array_split(test,max(1,(len(test)+1023)//1024))])
    return prediction,dict(weights=state,hidden=hidden,validation_mse=best,
                           parameters=sum(p.numel() for p in model.parameters()))
