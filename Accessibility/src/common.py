import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def read_json(path):
    return json.loads(Path(path).read_text())

def seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:4],'little')

def save(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n')

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def haar(d,rng):
    q,r=np.linalg.qr(rng.normal(size=(d,d)))
    return q*np.where(np.diag(r)>=0,1.,-1.)[None,:]

def whitening(x):
    mean=x.mean(0);c=(x-mean).T@(x-mean)/len(x)
    val,vec=np.linalg.eigh(c)
    return mean,(vec/np.sqrt(np.maximum(val,1e-8)))@vec.T,val

def interval(values):
    from scipy.stats import t
    a=np.array(values,float);n=len(a);sd=float(a.std(ddof=1)) if n>1 else 0.
    half=float(t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else 0.
    return dict(n=n,mean=float(a.mean()),sd=sd,ci95=[float(a.mean()-half),float(a.mean()+half)])

def config(path=None): return json.loads(Path(path or ROOT/'configs/pilot.json').read_text())

def protocol_path(snapshot, name):
    """Locate a protocol in either historical or reorganized source snapshots."""
    old = Path(snapshot)/'Accessibility'/name
    return old if old.exists() else Path(snapshot)/'Accessibility/docs/protocols'/name

def cases(cfg):
    for world in cfg['worlds']:
        for architecture in cfg['architectures']:
            for method in cfg['objectives']:
                for s in cfg['seeds']:
                    yield world,architecture,method,s

def name(world,architecture,method,s): return f"{world['name']}__{architecture}__{method}__s{s}"
