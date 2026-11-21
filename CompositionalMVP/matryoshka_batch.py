"""Experimental equivalent seed batching; not admitted to the campaign yet.

Uses the canonical loss, cell and parameter projection through functional_call.
Only disposable parity/performance fixtures may use this until independent audit.
"""
from __future__ import annotations

import copy
import time
import torch
from torch import nn
from torch.func import functional_call, grad_and_value, stack_module_state

from matryoshka_core import make_model, noise_bank


class LossWrapper(nn.Module):
    def __init__(self, model, objective="nested"):
        super().__init__()
        self.model=model
        self.objective=objective

    def forward(self,x=None,noise=None,project=False):
        if project:
            self.model.project_()
            return self.model.head.bias.sum()*0
        return self.model.loss(x,objective=self.objective,noise=noise)[0]


class SeedBatch:
    """Independent parameter/optimizer coordinates along a leading seed axis."""
    def __init__(self, models, objective="nested"):
        self.configs=[model.export_config() for model in models]
        wrappers=[LossWrapper(model,objective) for model in models]
        self.params,all_buffers=stack_module_state(wrappers)
        self.buffers={name:value[0] for name,value in all_buffers.items()}
        self.template=copy.deepcopy(wrappers[0]).to("meta")
        self.objective=objective
        self.size=len(models)
        self.optimizer=torch.optim.AdamW(list(self.params.values()),lr=.0003,
                        weight_decay=.01,betas=(.9,.999),eps=1e-8,foreach=False)
        def loss_fn(parameters,x,noise):
            return functional_call(self.template,(parameters,self.buffers),(x,noise))
        self._gradient=torch.vmap(grad_and_value(loss_fn),in_dims=(0,0,0))
        def project_fn(parameters):
            return functional_call(self.template,(parameters,self.buffers),(),{"project":True})
        self._project=torch.vmap(project_fn,in_dims=0)

    def gradients(self,x,noise):
        return self._gradient(self.params,x,noise)

    def step(self,x,noise):
        self.optimizer.zero_grad(set_to_none=True)
        gradients,values=self.gradients(x,noise)
        for key,parameter in self.params.items():
            parameter.grad=gradients[key]
        self.optimizer.step()
        with torch.no_grad():
            self._project(self.params)
        return values.detach()

    def member_state(self,index):
        return {name.removeprefix("model."):value[index].detach().clone()
                for name,value in self.params.items()} | {
               name.removeprefix("model."):value.detach().clone()
                for name,value in self.buffers.items()}


class DenseSeedBatch(SeedBatch):
    """Same canonical algebra with an explicit leading seed axis and autograd."""
    def __init__(self,models,objective="nested"):
        super().__init__(models,objective)
        self.model=models[0]

    @staticmethod
    def linear(x,w,b=None):
        result=torch.bmm(x,w.transpose(1,2).contiguous())
        return result if b is None else result+b[:,None]

    def values(self,x,noise):
        p=self.params
        h=x
        for layer in (0,2,4):
            h=self.linear(h,p[f'model.reader.{layer}.weight'],p[f'model.reader.{layer}.bias'])
            h=torch.tanh(h) if layer==4 else torch.nn.functional.gelu(h)
        eta=self.model.eta
        if not self.model.recursive:
            root=(h+noise[:,:,1])/(1+eta)
        else:
            current=(h.reshape(self.size,x.shape[1],16,64)+noise[:,:,16:32])/(1+eta)
            prepared=[]
            for i,cell in enumerate(self.model.cells):
                row=cell.row;col=cell.col;idx=row*64+col
                linear=p[f'model.cells.{i}.linear']
                dense=linear.new_zeros((self.size,2,4096)).scatter(2,idx.expand(self.size,2,-1),linear).reshape(self.size,2,64,64)
                prod=None
                if cell.rank:
                    packed=p[f'model.cells.{i}.products']
                    prod=packed.new_zeros((self.size,2,cell.rank,4096)).scatter(3,idx.expand(self.size,2,cell.rank,-1),packed)
                    prod=prod.reshape(self.size,2,cell.rank,64,64).permute(0,1,3,2,4).reshape(self.size,2,64*cell.rank,64)
                prepared.append((dense,prod))
            for level,start in enumerate((8,4,2,1)):
                i=0 if len(self.model.cells)==1 else level
                cell=self.model.cells[i];linear,prod=prepared[i]
                u=current[:,:,::2].reshape(self.size,-1,64)
                v=current[:,:,1::2].reshape(self.size,-1,64)
                if self.model.config.condition=='one_child':v=torch.zeros_like(v)
                main=self.linear(u,linear[:,0])+self.linear(v,linear[:,1])+p[f'model.cells.{i}.bias'][:,None]
                if prod is not None:
                    a=self.linear(u,prod[:,0]).reshape(self.size,-1,64,cell.rank)
                    b=self.linear(v,prod[:,1]).reshape(self.size,-1,64,cell.rank)
                    main=main+(a*b*p[f'model.cells.{i}.mix'][:,None]).sum(-1)
                current=(main.reshape(self.size,x.shape[1],start,64)+noise[:,:,start:2*start])/(1+eta)
            root=current[:,:,0]
        widths=(64,) if self.objective=='full' else (8,16,32,64)
        values=[]
        for m in widths:
            prediction=self.linear(root[:,:,:m],p['model.head.weight'][:,:,:m],p['model.head.bias'])
            values.append((prediction-x).square().mean((1,2)))
        return torch.stack(values).mean(0)

    def gradients(self,x,noise):
        values=self.values(x,noise)
        gradient=torch.autograd.grad(values.sum(),tuple(self.params.values()))
        return dict(zip(self.params,gradient)),values

    def step(self,x,noise):
        self.optimizer.zero_grad(set_to_none=True)
        values=self.values(x,noise)
        values.sum().backward()
        self.optimizer.step()
        with torch.no_grad():self._project(self.params)
        return values.detach()


def sync(device):
    if str(device)=="mps":torch.mps.synchronize()


def fixture(device="cpu",input_dim=96,count=2,batch=4,steps=2,kind=SeedBatch):
    models=[make_model(input_dim,seed=s,device=device) for s in range(count)]
    separate=[copy.deepcopy(model) for model in models]
    optimizers=[torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01,
                                 betas=(.9,.999),eps=1e-8,foreach=False) for model in separate]
    grouped=kind(models)
    records=[]
    for step in range(steps):
        torch.manual_seed(900+step)
        x=torch.randn(count,batch,input_dim,device=device)
        noise=torch.stack([noise_bank(batch,seed=step*100+s,device=device) for s in range(count)])
        gradients,values=grouped.gradients(x,noise)
        max_gradient=0.;max_loss=0.
        for s,(model,opt) in enumerate(zip(separate,optimizers)):
            opt.zero_grad(set_to_none=True)
            loss,_=model.loss(x[s],noise=noise[s]);loss.backward()
            max_loss=max(max_loss,float((loss-values[s]).abs().detach()))
            for name,p in model.named_parameters():
                max_gradient=max(max_gradient,float((p.grad-gradients['model.'+name][s]).abs().max().detach()))
            opt.step();model.project_()
        grouped.step(x,noise)
        max_update=max(float((value-grouped.member_state(s)[name]).abs().max())
                       for s,model in enumerate(separate) for name,value in model.state_dict().items()
                       if value.is_floating_point())
        records.append({"step":step,"loss_max_error":max_loss,"gradient_max_error":max_gradient,
                        "updated_parameter_max_error":max_update})
    return records


if __name__=="__main__":
    import argparse,json
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cpu');parser.add_argument('--benchmark',action='store_true');parser.add_argument('--dense',action='store_true')
    args=parser.parse_args();torch.set_num_threads(2)
    kind=DenseSeedBatch if args.dense else SeedBatch
    print(json.dumps({'parity':fixture(args.device,kind=kind)}),flush=True)
    if args.benchmark:
        device=args.device;count=5;batch=32;dim=3072
        models=[make_model(dim,seed=s,device=device) for s in range(count)]
        grouped=kind(models)
        x=torch.randn(count,batch,dim,device=device)
        noise=torch.stack([noise_bank(batch,seed=s,device=device) for s in range(count)])
        for _ in range(5):grouped.step(x,noise)
        sync(device);start=time.perf_counter()
        for _ in range(20):grouped.step(x,noise)
        sync(device);elapsed=time.perf_counter()-start
        print(json.dumps({'seconds_per_five_seed_step':elapsed/20,'seconds_per_seed_step':elapsed/100}),flush=True)
