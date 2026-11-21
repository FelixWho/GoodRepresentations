import torch
from torch import nn

class Encoder(nn.Module):
    def __init__(self,inputs,d,architecture,width,mean,std,seed):
        super().__init__();torch.manual_seed(seed)
        self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer('std',torch.as_tensor(std,dtype=torch.float32))
        self.net=nn.Linear(inputs,d) if architecture=='linear' else nn.Sequential(
            nn.Linear(inputs,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),
            nn.Linear(width,width),nn.Tanh(),nn.Linear(width,d))
    def forward(self,x):return self.net((x-self.mean)/self.std)

@torch.no_grad()
def encode(model,x):
    return torch.cat([model(torch.as_tensor(b,dtype=torch.float32,device=model.mean.device)) for b in __import__('numpy').array_split(x,max(1,(len(x)+1023)//1024))]).cpu().numpy().astype(float)

def load(path):
    p=torch.load(path,map_location='cpu',weights_only=False)
    m=Encoder(**p['constructor']);m.load_state_dict(p['state']);m.eval()
    return m,p
