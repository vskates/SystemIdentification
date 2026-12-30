"""Common deterministic PyTorch interface to the three adapted correction models."""
from pathlib import Path
import math
import numpy as np
from scipy.signal import firwin, filtfilt
import torch
from torch import nn
from adapters import roblue_core as core
from adapters.rv2_physics import acceleration, mass_mul, TRUTH, INERTIA, FV, FC

def raw(path,ids):
    from data.birdy_inputs import hybrid_records
    q,v,u=[torch.from_numpy(t).double() for t in hybrid_records(path,ids)]
    return torch.cat([q,v,u],dim=-1)

DT=1/140
def training_data(r,method,cut):
    if method=='nnap':
        return r
    q,u=r[:,:,:6],r[:,:,12:]
    if method=='nnodes':
        h=firwin(31,cut,fs=1/DT)
        def lowpass(y):
            return torch.from_numpy(filtfilt(h,[1.],y.numpy(),axis=1).copy())
        q,u=lowpass(q),lowpass(u)
        v=q.diff(dim=1)/DT
        return torch.cat([q,torch.cat([v[:,:1],v],1),u],-1)
    core.filter_from=round(cut*DT*q.size(1))+1
    # The authors' real FFT uses one full even-length period per record.
    q,v,a,u=[torch.stack(t) for t in zip(*(core.diff_fd(x,y,dt=DT) for x,y in zip(q,u)))]
    return torch.cat([q,v,u,a],-1)

class Mechanical(nn.Module):
    enable_parts_dict=False
    def __init__(self,sign=False):
        super().__init__()
        self.sign=sign
        self.ids=INERTIA+FV+(FC if sign else [])
        init=TRUTH.clone()*.8
        if not sign:init[FC]=0.
        self.register_buffer('initial',init)
        self.delta=nn.Parameter(torch.zeros(len(self.ids)))
    def values(self):
        p=self.initial.clone()
        # A local, bounded parameterization, identical for all methods.
        p[self.ids]+=self.initial[self.ids].abs().clamp_min(.0001)*.6*self.delta.tanh()
        return p
    def forward(self,x,u):
        p=self.values()
        if self.sign:
            u=u-p[FC]*x[:,6:].sign()
            p=p.clone();p[FC]=0.
        return torch.cat([x[:,6:],acceleration(x,u,p)],1)

class NNAP(nn.Module):
    """Six independent ReLU MLPs 1-H-1, implemented via batched matrix products."""
    def __init__(self,width=292):
        super().__init__()
        self.w=nn.Parameter(torch.empty(6,1,width).uniform_(-1,1))
        self.b=nn.Parameter(torch.empty(6,1,width).uniform_(-1,1))
        bound=1/math.sqrt(width)
        self.out=nn.Parameter(torch.empty(6,width,1).uniform_(-bound,bound))
        self.offset=nn.Parameter(torch.zeros(6))
    def forward(self,x):
        a=torch.relu(torch.baddbmm(self.b,x.T.contiguous().unsqueeze(2),self.w))
        return torch.bmm(a,self.out)[:,:,0].T+self.offset

class Hybrid(nn.Module):
    def __init__(self,method,train,cfg):
        super().__init__()
        self.method=method
        self.enabled=False
        self.phy=Mechanical(cfg.get('sign',False))
        x=train.reshape(-1,train.size(-1))
        self.register_buffer('mu',x[:,:18].mean(0))
        self.register_buffer('sd',x[:,:18].std(0).clamp_min(1e-8))
        if method=='nnodes':
            self.net=nn.ModuleDict(dict(norm=nn.LayerNorm(18),cell=nn.GRUCell(18,32),out=nn.Linear(32,6)))
            self.net.log_th=nn.Parameter(torch.tensor(math.log(.02)))
            self.register_buffer('gain',self.sd[12:].clamp(2,12))
        elif method=='nnap':
            self.net=NNAP(cfg.get('width',292))
        elif method=='phyann':
            self.ro=core.F_robust_nn(12,6,self.phy,None)
            self.net=self.ro.nn
            self.register_buffer('res_mean',torch.zeros(6))
            self.register_buffer('res_std',torch.ones(6))
            self.register_buffer('a_std',x[:,18:].std(0).clamp_min(1e-8))
            self.sync()
        else: raise ValueError(method)
    def sync(self):
        if self.method!='phyann':return
        for name,part in [('pos',slice(0,6)),('v',slice(6,12)),('u',slice(12,18))]:
            setattr(self.ro,name+'_mean',self.mu[part])
            setattr(self.ro,name+'_std',self.sd[part])
        self.ro.res_mean=self.res_mean
        self.ro.res_std=self.res_std
        self.ro.disable_nn=not self.enabled
        self.ro.pvu_mean_set=True
    @torch.no_grad()
    def enable(self,train):
        if self.method=='phyann':
            x=train.flatten(0,1)
            err=x[:,18:]-self.phy(x[:,:12],x[:,12:18])[:,6:]
            self.res_mean.copy_(err.mean(0));self.res_std.copy_(err.std(0).clamp_min(1e-8))
        self.enabled=True
        self.sync()
    def step(self,x,u,h):
        # x=(q,v), u is already the joint torque. d is in Nm except for PHY + ANN.
        if self.method=='phyann':
            a=self.ro(x,u)[:,6:]
            return a,h,None
        if not self.enabled:
            return self.phy(x,u)[:,6:],h,None
        if self.method=='nnap':
            d=self.net(x[:,6:]/self.sd[6:12])
        else:
            if h is None:h=x.new_zeros((len(x),32))
            z=self.net.norm((torch.cat([x,u],1)-self.mu)/self.sd)
            d=self.gain*torch.tanh(self.net.out(h))
            h=h+(self.net.cell(z,h)-h)*(DT/self.net.log_th.exp().clamp_min(DT))
        return self.phy(x,u-d)[:,6:],h,d
    def rollout(self,series):
        x=series[:,0,:12]
        h=None
        states=[]; penalty=0.
        for u in series[:,:-1,12:18].unbind(1):
            a,h,d=self.step(x,u,h)
            if d is not None and torch.is_grad_enabled():
                penalty=penalty+d.square().mean()
            x=x+DT*torch.cat([x[:,6:],a],1)
            states.append(x)
        return torch.stack(states,1),penalty/len(states)
    def acc_loss(self,z):
        a=self.ro(z[:,:12],z[:,12:18])[:,6:]
        return ((a-z[:,18:])/self.a_std).square().mean()

def windows(data,horizon,stride=None):
    k=data.size(1)-horizon
    starts=torch.arange(0,k,stride or horizon)
    if starts[-1]!=k-1:starts=torch.cat([starts,torch.tensor([k-1])])
    return data[:,starts[:,None]+torch.arange(horizon+1)].flatten(0,1)

@torch.no_grad()
def scores(model,recordings,H=12,detail=False):
    z=windows(recordings,H)
    pred,_=model.rollout(z)
    err=(pred-z[:,1:,:12]).reshape(len(recordings),-1,H,12)
    if not torch.isfinite(err).all():raise FloatingPointError('Non-finite rollout')
    rms=lambda e:e.square().mean((1,2,3)).sqrt().numpy()
    ans=dict(q=rms(err[:,:,:,:6]),v=rms(err[:,:,:,6:]))
    if detail:
        ans.update(q_end=rms(err[:,:,-1:,:6]),v_end=rms(err[:,:,-1:,6:]))
    return ans

