"""Identical TUDOR records for five estimators. Selection has no access to the oracle."""
import argparse, time
from types import SimpleNamespace
import train as original
from estimation import guided, pem_fit
from mechanics import *
I=torch.eye(12)
METHODS=['4.'+str(k) for k in range(1,6)]
CONFIG={
 '4.1':[(.004,1.,9),(.004,.1,9)],
 '4.2':[(.004,.3,9),(.004,1.,9)],
 '4.3':[(.004,.1,9),(.004,1.,9)],
 '4.4':[(.004,1.,9),(.001,1.,33)],
 '4.5':[(4.,.02,0),(12.,.02,0)]} # lambda and zeta for 4.5
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def identity(y):return y.clone()
def data(dest,name):
    protocol=read(dest/'data/protocol.json')
    assert protocol['source_sha256']==DATA_HASH and protocol['p']==P.tolist()
    path=dest/'data'/(name+'.npz')
    meta=protocol['splits'][name]
    assert sha(path)==meta['sha']
    with np.load(path) as a:
        assert set(a.files)=={'rep_id','x','u'} and a['rep_id'].tolist()==meta['ids']
        return torch.tensor(a['x']),torch.tensor(a['u'])
def make(method,y,u,seed):
    torch.manual_seed(seed)
    if method=='4.5':
        from zheng import RHONN
        return RHONN(y,u,seed)
    return original.Network(y,torch.cat([u,u[:,-1:]],1),obs=I,width=20)
def rms(t):return t.square().mean().sqrt()
def track(pred,ref):
    err=(pred[:,1:]-ref[:,1:])@H.T
    return {k:float(rms(e)) for k,e in zip(('q','dq','s'),err.split([2,2,4],-1))}
def val(net,y,u,normal):
    with torch.no_grad():
        pred=rollout(y[:,0],u,net,mode=0)
        v=track(pred,y)
        return dict(**v,score=original.score(v,normal))
def train_one(dest,method,label,seed,option):
    y,u=data(dest,'train')
    vy,vu=data(dest,'validation')
    net=make(method,y,u,seed)
    lr,w,n=CONFIG[method][option]
    args=SimpleNamespace(lr=lr,weight=w,pem_horizon=n,batch=80,epochs=12)
    out=dest/method/label
    out.mkdir(parents=True,exist_ok=True)
    stats=[]
    start_time=time.perf_counter()
    x=y[:,0]
    nom=rollout(x,u,mode=0)
    sc=track(nom,y)
    scale=(nom[:,1:]-y[:,1:]).square().mean((0,1)).sqrt().clamp_min(1.e-6)*2
    best=None
    def save(stage,epoch,loss=None):
        nonlocal best
        m=val(net,vy,vu,sc)
        row=dict(stage=stage,epoch=epoch,loss=loss,**m)
        if stage!='zero' and (best is None or m['score']<best['score']):
            best=row
            torch.save(net.state_dict(),out/'model.pt')
        stats.append(row)
        write(out/'history.json',stats)
    save('zero',0)
    if method=='4.5':
        from zheng import fit
        details=fit(net,y,u,save,args)
        write(out/'obe.json',details)
    elif method=='4.4':
        pem_fit(net,y,u,scale,save,args,H=I,init=identity)
    else:
        ic=None
        extra=None
        u100=torch.cat((u,u[:,-1:]),dim=1)
        if method=='4.1':extra=original.Projection(net,nom,u100)
        if method=='4.2':extra=original.Weak(net,y,u100)
        pars=[dict(params=net.parameters())]
        if method=='4.3':
            ic=guided(net,y,u100,nom,scale,save,args,H=I,init=identity)
            ic0=ic.detach().clone()
            ic.requires_grad_(True)
            pars.append(dict(params=[ic]))
        opt=torch.optim.Adam(pars,lr=lr)
        for ep in range(1,args.epochs+1):
            losses=[]
            for idx in torch.randperm(len(y)).split(args.batch):
                opt.zero_grad()
                initial=x[idx] if ic is None else ic[idx]
                forecast=rollout(initial,u[idx],net)
                loss=((forecast-y[idx])/scale).square().sum(-1).mean()/3
                if extra is not None:loss=loss+w*extra(idx)
                if ic is not None:loss=loss+w*(ic[idx]-ic0[idx]).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(float(loss.detach()))
            save('simulation',ep,float(np.mean(losses)))
    net.load_state_dict(torch.load(out/'model.pt',weights_only=True))
    assert abs(val(net,vy,vu,sc)['score']-best['score'])<1.e-10
    info=dict(method=method,seed=seed,option=option,settings=CONFIG[method][option],
              params=sum(a.numel() for a in net.parameters()),selected=best,
              train=val(net,y,u,sc),train_base=sc,
              model_sha=sha(out/'model.pt'),protocol=sha(dest/'data/protocol.json'))
    write(out/'selection.json',info)
    print(method,label,seed,round(time.perf_counter()-start_time,1),best,flush=True)
def freeze(dest,m):
    root=dest/m
    win=min('AB',key=lambda lab:read(root/lab/'selection.json')['selected']['score'])
    sig={}
    for label,seed in [(win,43),('s42',42),('s44',44)]:
        path=root/label
        meta=read(path/'selection.json')
        assert meta['option']=='AB'.index(win) and meta['seed']==seed and meta['method']==m
        assert meta['protocol']==sha(dest/'data/protocol.json') and meta['selected']['stage']!='zero'
        assert meta['model_sha']==sha(path/'model.pt')
        sig[label]=sha(path/'selection.json')
    return sig

def fit_all(dest,m):
    for k,label in enumerate('AB'):train_one(dest,m,label,43,k)
    k=min((0,1),key=lambda l:read(dest/m/'AB'[l]/'selection.json')['selected']['score'])
    for seed in [42,44]:train_one(dest,m,'s'+str(seed),seed,k)
    write(dest/m/'frozen.json',freeze(dest,m))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest',type=Path)
    ap.add_argument('method',choices=METHODS)
    a=ap.parse_args()
    fit_all(a.dest,a.method)
