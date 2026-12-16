"""Untrained input integration example. Returns features only."""
import torch
from torch import nn
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.image=nn.Sequential(nn.Conv2d(2,8,5,stride=2,padding=2),nn.SiLU(),nn.Conv2d(8,16,3,stride=2,padding=1),nn.SiLU())
        self.mix=nn.Sequential(nn.Linear(17,32),nn.SiLU())
    def forward(self,b):
        x,h,m=b['X'],b['height_mask'],b['spatial_mask']
        valid=h[:,:,None,None]&m[:,None]
        u=torch.stack([x.masked_fill(~valid,0),valid.float()],2).flatten(0,1)
        f=self.image(u)
        weights=torch.nn.functional.avg_pool2d(u[:,1:],4)
        pooled=(f*weights).sum((2,3))/weights.sum((2,3)).clamp_min(1)
        z=b['relative_z'].masked_fill(~h,0)
        features=self.mix(torch.cat([pooled.reshape(*h.shape,-1),z[...,None]],-1))
        return (features*h[...,None]).sum(1)/h.sum(1,keepdim=True).clamp_min(1)
