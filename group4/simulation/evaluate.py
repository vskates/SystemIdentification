"""Frozen test. Prediction is made before reading the clean state at future samples."""
from study import *
import csv

def stats(pred,ref,r,true):
    e=track(pred,ref)
    rel=100*((r-true).square().sum((0,1))/true.square().sum((0,1))).sqrt()
    names=['F2','M2','F3','M3','Q2','Q3']
    return dict(**e,E_eta=float(rms(rel[:4])),E_q=float(rms(rel[4:])),
                **dict(zip(names,rel.tolist())))

@torch.no_grad()
def run(dest,only=None):
    methods=METHODS if only is None else [only]
    suffix="" if only is None else "_"+only
    choices={m:read(dest/m/'frozen.json') for m in methods}
    for m in methods:
        assert choices[m]==freeze(dest,m)
    y,u=data(dest,'test')
    tr,tu=data(dest,'train')
    models=[]
    for m,labels in {'3.1':['base'],**choices}.items():
        for label in labels:
            path=dest/m/label
            path.mkdir(exist_ok=True,parents=True)
            if m=='3.1':net=None
            else:
                meta=read(path/'selection.json')
                assert meta['params']==426
                net=make(m,tr,tu,meta['seed'])
                net.load_state_dict(torch.load(path/'model.pt',weights_only=True))
                net.eval()
            pred=rollout(y[:,0],u,net,mode=0)
            assert torch.isfinite(pred).all()
            torch.testing.assert_close(pred[:,0],y[:,0])
            models.append((m,label,path,net,pred))
    test=dest/'data/reference.npz'
    assert sha(test)==read(dest/'data/protocol.json')['reference_sha']
    with np.load(test) as a:
        assert a['rep_id'].tolist()==['Rep. 009','Rep. 010']
        x=torch.tensor(a['x']);r=torch.tensor(a['r'])
    # No held-out labels until all trajectories have been simulated.
    assert torch.allclose(transition(x[:,:-1],u,r)[0],x[:,1:],atol=1.e-11,rtol=1.e-11)
    rows=[]
    for m,label,path,net,pred in models:
        est=net(x[:,:-1],u) if net is not None else torch.zeros_like(r)
        assert torch.isfinite(est).all()
        np.savez_compressed(path/'test.npz',x=pred.numpy(),r=est.numpy())
        for split,selection in [('test',slice(None)),('009',slice(80)),('010',slice(80,None))]:
            s=stats(pred[selection],x[selection],est[selection],r[selection])
            rows.append(dict(method=m,label=label,split=split,**s))
    with (dest/('scores'+suffix+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    summary={}
    for m in ['3.1']+methods:
        d=summary[m]={}
        for split in ['test','009','010']:
            values=[a for a in rows if a['method']==m and a['split']==split]
            d[split]={name:{k:float(fn([a[k] for a in values])) for k in s} for name,fn in (
                ('mean',np.mean),('sd',lambda seq:np.std(seq,ddof=1) if len(seq)>1 else 0.))}
        print(m,{k:round(v,6) for k,v in d['test']['mean'].items()})
    write(dest/('summary'+suffix+'.json'),summary)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest',type=Path)
    ap.add_argument('--only',choices=METHODS)
    a=ap.parse_args()
    run(a.dest,a.only)
