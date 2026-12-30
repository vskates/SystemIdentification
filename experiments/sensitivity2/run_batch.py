import os
"""Vectorized group 2 fits. One optimizer, initialization, held-out selection per (j,s)."""
import torch, numpy as np,sys,time,json,math,os,hashlib
import torch.nn.functional as F
from pathlib import Path
from phys import here,dyn,invoke
from experiments.hybrid_runs import raw,training_data,Hybrid,windows,configs,batches,FC,FV,INERTIA,TRUTH,DEFAULT,BASE,DT
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
dest=Path(os.environ.get("SPAN_WORK","runs/sensitivity2"))
starts=np.load(here/'initial.npz')
np.testing.assert_array_equal(starts['p'],TRUTH.numpy())
assert hashlib.sha256(DEFAULT.read_bytes()).hexdigest()==BASE['data_sha256']
checkrng=np.random.default_rng(20261229)
np.testing.assert_array_equal(starts['p0'],starts['p']*(1+checkrng.normal(0,.15,(25,52))))
rawall=raw(DEFAULT,list(range(52)))
raw_win=windows(rawall,12).reshape(52,-1,13,18).cuda()
SEED=42
cfgs=json.loads(Path('experiments/group2_defaults.json').read_text())
def datafor(m):
    cfg=configs(m)[cfgs[m+'-sign' if m=='nnodes' else m]['config']]
    cfg['sign']=m=='nnodes'
    train=training_data(rawall,m,cfg['cut'])
    torch.manual_seed(SEED)
    example=Hybrid(m,train[:1],cfg)
    return cfg,train,example
def linear(x,n,key):
    return torch.bmm(x,n[key+'.weight'].transpose(1,2))+n[key+'.bias'][:,None,:]
def var(t,B):return t.detach().clone().unsqueeze(0).repeat(B,*([1]*t.ndim)).contiguous().cuda()
def tensoridx(a):return torch.as_tensor(a,device='cuda',dtype=torch.long)
class Fit:
    def __init__(self,m,base,ids):
        cfg,train,example=base
        self.cfg=cfg;self.name=m;self.ids=ids;self.B=B=len(ids);self.y=ids//25
        self.j=tensoridx(self.y)
        self.s=tensoridx(ids%25)
        self.val=(self.j+1)%52
        self.init=torch.from_numpy(starts['p0'][ids%25]).cuda()
        self.fc=tensoridx(FC);self.ix=tensoridx(example.phy.ids)
        if not cfg['sign']:self.init[:,self.fc]=0
        self.scale=.6*self.init[:,self.ix].abs().clamp_min(.0001)
        self.delta=torch.zeros_like(self.scale)
        self.net={k:var(t,B) for k,t in example.net.named_parameters()}
        self.mu=train[:,:,:18].mean(1).cuda()[self.j,None,:]
        self.sd=train[:,:,:18].std(1).clamp_min(1.e-8).cuda()[self.j,None,:]
        self.gain=self.sd[:,:,12:].clamp(2,12)
        self.enabled=False
        if m=='phyann':
            self.data=train.cuda()
            self.astd=train[:,:,18:].std(1).clamp_min(1.e-8).cuda()[self.j,None,:]
        else:self.data=windows(train,12).reshape(52,-1,13,18).cuda()
        self.zero=torch.zeros_like(self.init[:,self.fc])
    def values(self):
        return self.init.index_copy(1,self.ix,self.init[:,self.ix]+self.scale*self.delta.tanh())
    def params(self):
        p=self.values()
        return (p.index_copy(1,self.fc,self.zero),p[:,None,self.fc]) if self.cfg['sign'] else (p,None)
    def ann(self,x,u):
        f=(torch.cat((x,u),-1)-self.mu)/self.sd
        z=torch.cat((f[:,:,6:12],f[:,:,:6],f[:,:,12:]),-1)
        n=self.net
        y=linear(z,n,'net_lin')+linear(F.relu(linear(z,n,'net_non_lin.net.0')),n,'net_non_lin.net.2')
        return self.resmu+self.ressd*y
    def nnap(self,v):
        x=v/self.sd[:,:,6:12]
        n=self.net
        if os.getenv('NAIVE')=='1':
            y=F.relu(x.transpose(1,2).unsqueeze(-1)*n['w']+n['b'])
            return (y@n['out']).squeeze(-1).transpose(1,2)+n['offset'][:,None,:]
        from narrow_ops import nnap
        return nnap(x,n)
    def rollout(self,series):
        x=series[:,:,0,:12].contiguous()
        p,fc=self.params()
        n=self.net
        h=x.new_zeros((*x.shape[:2],32)) if self.name=='nnodes' and self.enabled else None
        y=[];pen=0.
        for u in series[:,:,:-1,12:18].unbind(2):
            v=x[:,:,6:];d=None
            if h is not None:
                z=(torch.cat((x,u),-1)-self.mu)/self.sd
                z=F.layer_norm(z,(18,))*n['norm.weight'][:,None,:]+n['norm.bias'][:,None,:]
                d=self.gain*linear(h,n,'out').tanh()
                K=n['cell.weight_ih'];H=n['cell.weight_hh']
                a1=(torch.bmm(z,K.transpose(1,2))+n['cell.bias_ih'][:,None,:]).chunk(3,-1)
                a2=(torch.bmm(h,H.transpose(1,2))+n['cell.bias_hh'][:,None,:]).chunk(3,-1)
                r=torch.sigmoid(a1[0]+a2[0]);gate=torch.sigmoid(a1[1]+a2[1])
                g=(a1[2]+r*a2[2]).tanh()
                nxt=g+gate*(h-g)
                h=h+(nxt-h)*(DT/torch.exp(n['log_th']).clamp_min(DT))[:,None,None]
            elif self.name=='nnap' and self.enabled:d=self.nnap(v)
            force=u
            if d is not None:
                force=force-d
                if torch.is_grad_enabled():pen=pen+d.square().mean((1,2))
            if fc is not None:force=force-fc*v.sign()
            a=dyn(x,force,p)
            if self.name=='phyann' and self.enabled:a=a+self.ann(x,u)
            x=x+DT*torch.cat((v,a),-1)
            y.append(x)
        return torch.stack(y,2),pen/12
    @torch.no_grad()
    def enable(self):
        if self.name=='phyann':
            p,_=self.params()
            self.phys={}
            for key,idx in [('train',self.j),('val',self.val)]:
                z=self.data[idx]
                a=dyn(z[:,:,:12],z[:,:,12:18],p)
                self.phys[key]=a
                if key=='train':
                    e=z[:,:,18:]-a
                    self.resmu=e.mean(1,keepdim=True); self.ressd=e.std(1,keepdim=True).clamp_min(1.e-8)
        self.enabled=True
    def loss(self,ix,valid=False):
        if self.name=='phyann':
            z=self.data[self.val] if valid else self.data[self.j[:,None],ix]
            if self.enabled:
                a=self.phys['val'] if valid else self.phys['train'][:,ix]
                a=a+self.ann(z[:,:,:12],z[:,:,12:18])
            else:a=dyn(z[:,:,:12],z[:,:,12:18],self.params()[0])
            return ((a-z[:,:,18:])/self.astd).square().mean((1,2))
        if valid:
            z=raw_win[self.val]; y,_=self.rollout(z)
            return (y[:,:,:,:6]-z[:,:,1:,:6]).square().mean((1,2,3)).sqrt()
        z=self.data[self.j[:,None],ix]
        y,r=self.rollout(z)
        return (y-z[:,:,1:,:12]).square().sum(-1).mean((1,2))+self.cfg['reg']*6*r
    @torch.no_grad()
    def test(self):
        allmetrics=[]
        for i in range(2,52):
            z=raw_win[(self.j+i)%52]
            y,_=self.rollout(z)
            e=(y-z[:,:,1:,:12]).reshape(self.B,-1,2,6)
            a=e.square().mean((1,3)).sqrt()
            # Evaluate the equivalent dry torque at observations, as in hybrid_runs.correction.
            p,fc=self.params()
            if self.name!='nnodes':
                X=z[:,:,:-1,:12].reshape(self.B,-1,12)
                if self.name=='nnap':d=self.nnap(X[:,:,6:])
                else:
                    U=z[:,:,:-1,12:18].reshape(self.B,-1,6)
                    d=-invoke(2,X,self.ann(X,U),p)
                err=d-TRUTH[FC].cuda()*(100*X[:,:,6:]).tanh()
            else:
                h=z.new_zeros((self.B,z.shape[1],32))
                n=self.net;errs=[]
                for sample in z[:,:,:-1,:].unbind(2):
                    v=sample[:,:,6:12]
                    d=self.gain*linear(h,n,'out').tanh()+fc*v.sign()
                    errs.append(d-self.dry*(100*v).tanh())
                    zz=F.layer_norm((sample-self.mu)/self.sd,(18,))*n['norm.weight'][:,None,:]+n['norm.bias'][:,None,:]
                    a1=(torch.bmm(zz,n['cell.weight_ih'].transpose(1,2))+n['cell.bias_ih'][:,None,:]).chunk(3,-1)
                    a2=(torch.bmm(h,n['cell.weight_hh'].transpose(1,2))+n['cell.bias_hh'][:,None,:]).chunk(3,-1)
                    g=(a1[2]+torch.sigmoid(a1[0]+a2[0])*a2[2]).tanh()
                    nxt=g+torch.sigmoid(a1[1]+a2[1])*(h-g)
                    h=h+(nxt-h)*(DT/torch.exp(n['log_th']).clamp_min(DT))[:,None,None]
                err=torch.stack(errs,2).flatten(1,2)
            allmetrics.append(torch.cat([a,err.square().mean((1,2)).sqrt()[:,None]],1))
        return torch.stack(allmetrics,1)
    def fit(self,steps=1920,graph=True):
        self.dry=TRUTH[FC].cuda()
        B=self.B;cfg=self.cfg;phy=self.name=='phyann'
        plan=([('physical',steps//3),('network',steps//3),('joint',steps//3)] if self.name=='nnodes' else
             [('physical',steps//2),('network',steps//2)] if phy else [('joint',steps)])
        checks=[]; traces=[];t0=time.time()
        for order,(phase,num) in enumerate(plan):
            if phase!='physical' and not self.enabled:self.enable()
            self.delta.requires_grad_(phase!='network')
            for par in self.net.values():par.requires_grad_(phase!='physical')
            params=[v for v in [self.delta,*self.net.values()] if v.requires_grad]
            sizes=[t.numel()//B for t in params]
            rates=[(cfg['plr'] if x is self.delta else cfg['lr'])*(.35 if self.name=='nnodes' and phase=='joint' else 1.) for x in params]
            lr=torch.cat([torch.full((w,),r,device='cuda') for w,r in zip(sizes,rates)])
            m=torch.zeros((B,sum(sizes)),device='cuda');v=torch.zeros_like(m)
            g=batches(self.data.shape[1],256 if phy else 64,SEED+order*4)
            seq=[next(g) for _ in range(num)]
            inds={}
            for sz in sorted(set(len(t) for t in seq)):
                inds[sz]=torch.stack([t for t in seq if len(t)==sz]).cuda()
            ofs={s:0 for s in inds}
            beta=torch.tensor([[1-.9**k,math.sqrt(1-.999**k)] for k in range(1,num+1)],device='cuda')
            coeff=torch.empty(2,device='cuda')
            def step(ix):
                loss=self.loss(ix)
                grad=torch.autograd.grad(loss.sum(),params)
                gg=torch.cat([t.reshape(B,-1) for t in grad],1)
                with torch.no_grad():
                    clip=(5./(gg.norm(dim=1,keepdim=True)+1.e-6)).clamp(max=1.)
                    gg.mul_(clip)
                    if phy and phase=='network':
                        gg.add_(torch.cat([t.reshape(B,-1) for t in params],1),alpha=cfg['reg'])
                    m.lerp_(gg,.1)
                    v.mul_(.999).addcmul_(gg,gg,value=.001)
                    update=(lr/coeff[0])*m/(v.sqrt()/coeff[1]+1.e-8)
                    for param,du in zip(params,update.split(sizes,dim=1)):
                        param.sub_(du.reshape_as(param))
                return loss.detach()
            graphs={}
            best=torch.full((B,),float('inf'),device='cuda')
            beststep=torch.zeros(B,device='cuda',dtype=torch.long)
            current=[self.delta,*self.net.values()]
            saved=[t.detach().clone() for t in current]
            for k,ix in enumerate(seq,1):
                sz=len(ix)
                idx=inds[sz][ofs[sz]];ofs[sz]+=1
                coeff.copy_(beta[k-1])
                if graph and k>12:
                    if sz not in graphs:
                        staticidx=idx.clone()
                        graph_obj=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph_obj,stream=torch.cuda.current_stream()):
                            result=step(staticidx)
                        graphs[sz]=(graph_obj,staticidx,result)
                    obj,staticidx,result=graphs[sz]
                    staticidx.copy_(idx);obj.replay();loss=result
                else: loss=step(idx)
                if k in (1,12,24,80) or k%(num//4)==0:
                    torch.cuda.synchronize()
                    if k%(num//4)==0:
                        with torch.no_grad():
                            vv=self.loss(None,True)
                            checks.append(torch.stack([loss.clone(),vv],1).cpu().numpy())
                            if order==len(plan)-1:
                                good=vv<best
                                best=torch.where(good,vv,best);beststep=torch.where(good,k,beststep)
                                for s,p in zip(saved,current):s.copy_(torch.where(good.view(-1,*([1]*(p.ndim-1))),p,s))
                    if k in (1,24,80,num//2,num) or k==num//4:
                        print(self.name,self.ids[0],phase,k,'loss',round(loss.mean().item(),8),'time',round(time.time()-t0,2),'GB',round(torch.cuda.max_memory_allocated()/1.e9,2),flush=True)
                    if not torch.isfinite(loss).all():raise ValueError(('unstable',self.name,phase,k,self.ids[~torch.isfinite(loss).cpu().numpy()]))
                if k==1:traces.append(self.values().detach().cpu().numpy())
            graphs.clear()
        with torch.no_grad():
            for s,p in zip(saved,current):p.copy_(s)
        assert bool((beststep>0).all())
        return dict(ids=self.ids,est=self.values().detach().cpu().numpy(),selected=beststep.cpu().numpy(),val=best.cpu().numpy(),trace=np.stack(checks),first=np.stack(traces),net=np.concatenate([t.detach().cpu().numpy().reshape(B,-1) for t in self.net.values()],axis=1))
def main():
    name=sys.argv[1]
    B,begin,end,steps=map(int,sys.argv[2:6])
    base=datafor(name)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for start in range(begin,end,B):
            fn=dest/f'{name}_{start:04d}_{steps}.npz'
            if fn.is_file():continue
            f=Fit(name,base,np.arange(start,min(start+B,end)))
            result=f.fit(steps,graph='NOGRAPH' not in os.environ)
            if 'NOTEST' not in os.environ:result['test']=f.test().cpu().numpy()
            assert all(np.isfinite(t).all() for t in result.values())
            np.savez(fn,**result)
            print('saved',fn,flush=True)
            del f,result
if __name__=='__main__':main()
