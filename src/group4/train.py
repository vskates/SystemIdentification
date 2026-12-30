"""Frozen 3.1 physics; four residual learning criteria, same simulator and held-out records."""
import argparse, csv, time, sys
from types import SimpleNamespace
from scipy.signal import butter,sosfiltfilt
from mechanics import *
from vendor.projection.core import calculate_orthogonalisation,Penalty

class Network(torch.nn.Module):
    def __init__(self,y,u,obs=H,width=24):
        super().__init__()
        self.obs=obs
        inp=torch.cat([y,u],-1)
        self.register_buffer('mean',inp.mean((0,1)))
        self.register_buffer('std',inp.std((0,1)))
        self.core=torch.nn.Sequential(torch.nn.Linear(inp.shape[-1],width),torch.nn.Tanh(),
                                      torch.nn.Linear(width,6),torch.nn.Tanh())
        torch.nn.init.zeros_(self.core[2].weight)
        torch.nn.init.zeros_(self.core[2].bias)
    def forward(self,x,u):
        return self.core((torch.cat((x@self.obs.T,u),-1)-self.mean)/self.std)
    def linearize(self,x,u):
        a,b=self.core[0],self.core[2]
        t=a((torch.cat((x@self.obs.T,u),-1)-self.mean)/self.std).tanh()
        r=b(t).tanh()
        d=len(self.obs)
        A=(a.weight[:,:d]/self.std[:d])@self.obs
        dr=(1-r.square())[...,None]*((b.weight*(1-t.square())[...,None,:])@A)
        return r,dr

def groupweights(sc):
    return torch.tensor([sc['q']*2**.5]*2+[sc['dq']*2**.5]*2+[sc['s']*2]*4)
def score(v,sc):
    return sum((v[k]/sc[k])**2 for k in ('q','dq','s'))/3
def loss_sim(net,x,u,y,scale):
    preds=rollout(x,u[:,:-1],net)@H.T
    return ((preds-y)/scale).square().sum(-1).mean()/3
@torch.no_grad()
def evaluate(net,data,sc=None):
    ids,y,u,x=data
    out=rollout(x,u[:,:-1],net,mode=0)@H.T
    m=metrics(out,y)
    if sc:m['score']=score(m,sc)
    return m,out

class Projection(Penalty):
    def __init__(self,net,nom,u):
        self.net=net
        idx=torch.randperm(nom[:,:-1].numel()//12)[:4096]
        data=SimpleNamespace(y=nom[:,:-1].reshape(-1,12)[idx].numpy(),
                             u=u[:,:-1].reshape(-1,2)[idx].numpy())
        self.U,xx,uu=calculate_orthogonalisation(self,data,x_meas=True)
        self.x=xx.double(); self.u=uu.double()
        self.base,J=transition(self.x,self.u,self.x[:,:6]*0,2)
        self.energy=float(J[...,12:].square().sum().clamp_min(1e-12))
        self.orthLambda=1/self.energy
    def calculate_orth_matrix(self,x,u):
        r=np.zeros((len(x),6));cols=[]
        for i in range(6):
            def step(sign):
                par=P.copy();par[i]*=1+sign*1e-4
                return transition(x,u,r,pars=solver_units(par))[0]
            cols.append(((step(1)-step(-1))/2e-4).flatten())
        G=torch.stack(cols,1)
        assert torch.linalg.matrix_rank(G)==6
        return G
    def calculate_xnet(self,x,u):
        return Step.apply(x,u,self.net(x,u),2)-self.base
    def __call__(self,idx):
        return self.calculate_orthogonalisation(self.x,self.u,self.U)

class Weak:
    def __init__(self,net,y,u):
        self.net=net;self.u=u
        if y.shape[-1]==12:
            self.x=y  # full noisy states in TUDOR simulation
        else:
            signal=y.numpy().reshape(-1,8000,8)
            # Calibrated H and smoothing only on the six complete training records.
            s=sosfiltfilt(butter(8,15,fs=100,output="sos"),signal[:,:,4:],axis=1)
            eta=s@np.linalg.inv(H[4:,:4].numpy()).T
            x=np.empty((*s.shape[:2],12))
            x[:,:,:4]=eta
            x[:,:,4:6]=signal[:,:,:2]/SX[4:6]
            x[:,:,6:10]=np.gradient(eta,.01,axis=1)*SX[:4]/SX[6:10]
            x[:,:,10:]=signal[:,:,2:4]/SX[10:]
            self.x=torch.tensor(x.reshape(-1,100,12))
        self.phi=(1-torch.linspace(-1,1,13)**2)**2
        self.phi/=self.phi.sum().clone()
        with torch.no_grad():
            a=self.x[:,:-1]
            r0=self.integral(transition(a,u[:,:-1],a[:,:,:6]*0)[0]-self.x[:,1:])
            self.scale=r0.square().mean((0,1)).sqrt().clamp_min(1e-6)
    def integral(self,v):
        # Summation by parts with zero end weights on interval midpoints.
        return v.unfold(1,len(self.phi),4)@self.phi
    def __call__(self,idx):
        a=self.x[idx];u=self.u[idx,:-1];x=a[:,:-1]
        pred=Step.apply(x,u,self.net(x,u),2)
        return (self.integral(pred-a[:,1:])/self.scale).square().mean()

def training(args):
    torch.manual_seed(args.seed)
    train=split('train');val=split('validation')
    ids,y,u,x=train
    net=Network(y,u)
    with torch.no_grad():
        nom=rollout(x,u[:,:-1],mode=0)
        sc=metrics(nom@H.T,y)
    np.testing.assert_allclose([sc[k] for k in ('q','dq','s')],[.11792967846427937,.30699229263415245,69.66030506168437],rtol=1e-8)
    scale=groupweights(sc)
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    stats=[]
    started=time.perf_counter()
    def checkpoint(stage,epoch,train_loss=None):
        nonlocal best
        m,_=evaluate(net,val,sc)
        row=dict(stage=stage,epoch=epoch,elapsed=round(time.perf_counter()-started,2),loss=train_loss,**m)
        print(json.dumps(row),flush=True);stats.append(row)
        if stage!='zero' and (best is None or m['score']<best['score']):
            best=row
            torch.save(net.state_dict(),out/'model.pt')
        (out/'history.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    best=None
    checkpoint('zero',0)
    extra=None;initial=None
    if args.method=='4.1':extra=Projection(net,nom,u)
    if args.method=='4.2':extra=Weak(net,y,u)
    if args.method=='4.3':
        from estimation import guided
        initial=guided(net,y,u,nom,scale,checkpoint,args)
    if args.method=='4.4':
        from estimation import pem_fit
        pem_fit(net,y,u,scale,checkpoint,args)
    else:
        params=[dict(params=net.parameters(),lr=args.lr)]
        if initial is not None:
            start=initial.detach().clone()
            initial.requires_grad_(True)
            params.append(dict(params=[initial],lr=args.lr))
        opt=torch.optim.Adam(params)
        for ep in range(1,args.epochs+1):
            losses=[]
            for idx in torch.randperm(len(x)).split(args.batch):
                opt.zero_grad()
                ic=x[idx] if initial is None else initial[idx]
                loss=loss_sim(net,ic,u[idx],y[idx],scale)
                if extra is not None:loss=loss+args.weight*extra(idx)
                if initial is not None:loss=loss+args.weight*(ic-start[idx]).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step();losses.append(float(loss.detach()))
            checkpoint('simulation',ep,float(np.mean(losses)))
    net.load_state_dict(torch.load(out/'model.pt',weights_only=True))
    tm,_=evaluate(net,train,sc);vm,_=evaluate(net,val,sc)
    assert abs(vm['score']-best['score'])<1e-10
    info=dict(method=args.method,seed=args.seed,epochs=args.epochs,batch=args.batch,lr=args.lr,
              weight=args.weight,pem_horizon=args.pem_horizon,data_sha=DATA_HASH,physical_params=P.tolist(),
              model_sha=hashlib.sha256((out/'model.pt').read_bytes()).hexdigest(),
              selected=best,train=tm,validation=vm,train_ids=ids,val_ids=val[0],
              count=sum(t.numel() for t in net.parameters()),baseline_train=sc)
    (out/'selection.json').write_text(json.dumps(info,indent=2,allow_nan=False))

def test(args):
    out=args.out; train=split('train')
    net=Network(*train[1:3])
    if args.method!='3.1':
        info=json.loads((out/'selection.json').read_text())
        assert info['method']==args.method and info['data_sha']==DATA_HASH
        assert info['model_sha']==hashlib.sha256((out/'model.pt').read_bytes()).hexdigest()
        net.load_state_dict(torch.load(out/'model.pt',weights_only=True))
    else:out.mkdir(parents=True,exist_ok=True)
    data=split('test')
    m,pred=evaluate(net,data)
    result=dict(method=args.method,metrics=m,records={k:metrics(p,t) for k,p,t in zip(data[0],pred.chunk(2),data[1].chunk(2))})
    np.savez_compressed(out/'predictions.npz',rep_id=data[0],model=pred.numpy().reshape(2,8000,8),horizon=100)
    (out/'test.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(args.method,m)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('method',choices=['3.1','4.1','4.2','4.3','4.4'])
    ap.add_argument('--seed',type=int,default=43)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--epochs',type=int,default=12)
    ap.add_argument('--batch',type=int,default=80)
    ap.add_argument('--lr',type=float,default=.004)
    ap.add_argument('--weight',type=float)
    ap.add_argument('--pem-horizon',type=int,choices=[9,33],default=9)
    ap.add_argument('--test',action='store_true')
    a=ap.parse_args()
    if a.out is None:
        a.out=ROOT/'runs'/'merit4_single'/a.method
        if a.test and a.method!='3.1' and not (a.out/'selection.json').exists():
            saved=Path(os.environ.get('GROUP4_OUT',ROOT/'runs'/'merit4_200g'))/a.method
            if (saved/'winner').is_file():
                a.out=saved/(saved/'winner').read_text().strip()
    if a.weight is None:a.weight={'4.1':1.,'4.2':.3,'4.3':.1,'4.4':1.,'3.1':0}[a.method]
    if a.method=='3.1' and not a.test:ap.error('Use 3.1 --test for pre-fitted reference')
    test(a) if a.test else training(a)
