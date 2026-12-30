"""BIRDy group 2. Fit/select without access to test arrivals. Score frozen checkpoints separately."""
import argparse, csv, hashlib, json, math, sys, time, copy, os
from pathlib import Path
import numpy as np
import torch
from adapters.hybrid import (raw,training_data,Hybrid,windows,scores,FC,FV,INERTIA,
                             TRUTH,mass_mul,acceleration,DT)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
BASE=json.loads(Path('experiments/group1_split.json').read_text())
METHODS=['nnodes','nnap','phyann']
SPLITS=['train','validation','test']
DEFAULT=Path('data/rv2sq_standard.npz')
def dump(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    tmp.replace(path)
def table(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def configs(method):
    # Same trial count for every method. Each tuple is (mechanical lr, network lr, filter Hz, regularization).
    options={
        'nnodes':[(.01,.003,6,.0001),(.025,.003,6,.0001),(.01,.008,12,.0001),(.025,.008,12,.001)],
        'nnap':[(.01,.001,0,.0001),(.025,.001,0,.0001),(.01,.003,0,.0001),(.025,.003,0,.001)],
        'phyann':[(.01,.001,6,1e-5),(.025,.001,6,1e-5),(.01,.003,12,1e-5),(.025,.003,12,1e-4)]}
    return [dict(plr=p,lr=l,cut=c,reg=r) for p,l,c,r in options[method]]
def batches(n,size,seed):
    g=torch.Generator().manual_seed(seed)
    while True:
        yield from torch.randperm(n,generator=g).split(size)

def train_one(method,train,val,cfg,steps,H,seed,out,initial=None):
    torch.manual_seed(seed)
    data=training_data(train,method,cfg['cut'])
    model=Hybrid(method,data,cfg)
    if initial is not None:
        model.phy.initial.copy_(initial)
        if not cfg['sign']:model.phy.initial[FC]=0.
    isphy=method=='phyann'
    z=data.flatten(0,1) if isphy else windows(data,H)
    valacc=training_data(val,method,cfg['cut']).flatten(0,1) if isphy else None
    if method=='nnodes':
        plan=[('physical',steps//3),('network',steps//3),('joint',steps-2*(steps//3))]
    elif method=='nnap':plan=[('joint',steps)]
    else:plan=[('physical',steps//2),('network',steps-steps//2)]
    trace=[]; best=float('inf'); state=None
    for phase,num in plan:
        if phase!='physical' and not model.enabled:model.enable(data)
        model.net.requires_grad_(phase!='physical')
        model.phy.requires_grad_(phase!='network')
        groups=[dict(params=model.phy.parameters(),lr=cfg['plr']),dict(params=model.net.parameters(),lr=cfg['lr'],weight_decay=cfg['reg'] if isphy else 0.)]
        if method=='nnodes' and phase=='joint':
            for g in groups:g['lr']*=.35
        opt=torch.optim.Adam(groups,betas=(.9,.999),eps=1e-8)
        it=batches(len(z),256 if isphy else 64,seed+len(trace))
        for k in range(1,num+1):
            batch=z[next(it)]
            opt.zero_grad(set_to_none=True)
            if isphy:
                loss=model.acc_loss(batch)
            else:
                y,r=model.rollout(batch)
                loss=(y-batch[:,1:,:12]).square().sum(-1).mean()+cfg['reg']*6*r
            if not torch.isfinite(loss):raise FloatingPointError((method,cfg,phase,k))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            if k%max(1,num//4)==0 or k==num:
                with torch.no_grad():
                    v=float(model.acc_loss(valacc)) if isphy else float(scores(model,val,H)['q'].mean())
                trace.append(dict(phase=phase,iteration=k,train_batch=float(loss.detach()),validation=v))
                if phase==plan[-1][0] and v<best:
                    best=v;state=copy.deepcopy(model.state_dict());selected=k
    model.load_state_dict(state);model.sync()
    vr=scores(model,val,H)
    torch.save(state,out/'weights.pt')
    table(out/'history.csv',trace)
    return dict(validation_q=float(vr['q'].mean()),validation_v=float(vr['v'].mean()),
        checkpoint_step=selected,last_phase=phase,validation_objective=best,
        network_parameters=sum(t.numel() for t in model.net.parameters()),physical_parameters=len(model.phy.ids),
        estimate=model.phy.values().detach().numpy().tolist(),training_rows=len(z))

def trial(root,protocol,trial_id,seed):
    cfg=protocol['configs'][trial_id];method=protocol['method']
    out=root/f'cfg{trial_id}-seed{seed}'
    if (out/'validation.json').exists():return json.loads((out/'validation.json').read_text())
    out.mkdir(exist_ok=True)
    t0=time.monotonic()
    train,val=[raw(protocol['dataset'],protocol[s]) for s in SPLITS[:2]]
    res=train_one(method,train,val,cfg,protocol['steps'],protocol['horizon'],seed,out)
    res.update(config=trial_id,seed=seed,seconds=round(time.monotonic()-t0,2))
    dump(out/'validation.json',res)
    print(method,trial_id,seed,'val(q)',round(res['validation_q'],7),res['seconds'],'s',flush=True)
    return res

def pick(root,prot):
    rows=[json.loads((root/f'cfg{i}-seed{s}'/'validation.json').read_text())
          for i in range(len(prot['configs'])) for s in prot['seeds']]
    table(root/'validation.csv',[{k:v for k,v in r.items() if k!='estimate'} for r in rows])
    val=[np.mean([r['validation_q'] for r in rows if r['config']==i]).item() for i in range(len(prot['configs']))]
    idx=int(np.argmin(val))
    sel=dict(index=idx,config=prot['configs'][idx],mean_validation_rmse_q=val,
             selected=[r for r in rows if r['config']==idx])
    dump(root/'selection.json',sel)
    return sel

@torch.no_grad()
def correction(model,z,H):
    # Equivalent torque of the unmodelled term, on identical observed states.
    # This is a function check, not a sensor reading of friction.
    z=windows(z,H); h=None; errors=[]
    p=model.phy.values()
    for sample in z[:,:-1].unbind(1):
        x,u=sample[:,:12],sample[:,12:]
        a,h,d=model.step(x,u,h)
        if model.method=='phyann':
            d=-mass_mul(x,a-model.phy(x,u)[:,6:],p)
        elif d is None:d=torch.zeros_like(u)
        if model.phy.sign:d=d+p[FC]*x[:,6:].sign()
        errors.append(d-TRUTH[FC]*torch.tanh(100*x[:,6:]))
    return torch.stack(errors,1)

@torch.no_grad()
def evaluate(root,test=True):
    prot=json.loads((root/'protocol.json').read_text())
    if sha(Path(prot['dataset']))!=prot['sha256']:raise ValueError('dataset mismatch')
    sel=json.loads((root/'selection.json').read_text())
    cfg=sel['config']; method=prot['method']; H=prot['horizon']
    records={s:raw(prot['dataset'],prot[s]) for s in SPLITS[:3 if test else 2]}
    train=training_data(records['train'],method,cfg['cut'])
    rows=[];weights=[]
    for seed in prot['seeds']:
        loc=root/f"cfg{sel['index']}-seed{seed}"
        model=Hybrid(method,train,cfg)
        for stage in ['before','after']:
            if stage=='after':
                model.load_state_dict(torch.load(loc/'weights.pt',map_location='cpu',weights_only=True))
                model.enabled=True; model.sync()
            p=model.phy.values()
            if stage=='after':weights.append(p.numpy())
            def perr(ids):return float((p[ids]-TRUTH[ids]).norm()/TRUTH[ids].norm()*100)
            for split,data in records.items():
                m=scores(model,data,H,True)
                ec=correction(model,data,H).reshape(len(data),-1,6).square().mean((1,2)).sqrt().numpy()
                for j,k in enumerate(prot[split]):
                    rows.append(dict(method=method,seed=seed,split=split,record=k,stage=stage,
                       q_rad=m['q'][j],dq_rad_s=m['v'][j],endpoint_rad=m['q_end'][j],endpoint_rad_s=m['v_end'][j],
                       equiv_dry_Nm=ec[j],inertia_pct=perr(INERTIA),viscous_pct=perr(FV)))
    table(root/'details.csv',rows)
    summary={**prot,'label':method+('-sign' if cfg['sign'] else ''),'scored_on':'test' if test else 'validation','selection':sel['index'],
             'config':cfg,'network_parameters':sel['selected'][0]['network_parameters'],'metrics':{}}
    for split in records:
        summary['metrics'][split]={}
        for stage in ('before','after'):
            subset=[r for r in rows if r['stage']==stage and r['split']==split]
            metrics={}
            for name in list(rows[0])[5:]:
                v=np.array([r[name] for r in subset]).reshape(len(prot['seeds']),-1)
                metrics[name]=float(v.mean())
                metrics[name+'_sd_records']=float(v.mean(0).std(ddof=int(v.shape[1]>1)))
                metrics[name+'_sd_seeds']=float(v.mean(1).std(ddof=int(v.shape[0]>1)))
            summary['metrics'][split][stage]=metrics
            if split==summary['scored_on']:summary['rmse_rad_'+stage]=metrics['q_rad']
    np.savez(root/'fit.npz',initial=model.phy.initial.numpy(),estimate=np.mean(weights,0),estimates=np.array(weights),
             truth=TRUTH.numpy(),ids=model.phy.ids,seeds=prot['seeds'])
    dump(root/'summary.json',summary)
    print(method,summary['scored_on'],summary['rmse_rad_before'],'->',summary['rmse_rad_after'],flush=True)
    return summary

def compare(paths):
    rows=[];anchor=None
    for path in paths:
        s=json.loads((path/'summary.json').read_text())
        key=[s[k] for k in ('sha256','train','validation','test','seeds','horizon','scored_on','protocol_version')]
        if anchor is not None and anchor!=key:raise ValueError('Different splits, seeds or horizons')
        anchor=key
        for split,stages in s['metrics'].items():
            for stage,m in stages.items():
                rows.append(dict(method=s['label'],split=split,stage=stage,**m))
                print(s['label'],split,stage,'q %.6f rad, dq %.6f rad/s, equivalent dry %.4f Nm'%(m['q_rad'],m['dq_rad_s'],m['equiv_dry_Nm']))
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method',choices=METHODS)
    parser.add_argument('--data',type=Path,default=DEFAULT)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--steps',type=int,help='Total updates across all stages, default from the BIRDy validation sweep')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--run',type=int)
    parser.add_argument('--val',type=int)
    parser.add_argument('--horizon',type=int,default=12)
    parser.add_argument('--validation-only',action='store_true')
    parser.add_argument("--all-seeds", action="store_true")
    parser.add_argument('--sweep',action='store_true')
    parser.add_argument('--config',type=int,choices=range(4),help='Override configuration chosen on BIRDy validation')
    parser.add_argument('--sign',action=argparse.BooleanOptionalAction,default=None,
                        help='NNODEs includes sign friction by default. Use --no-sign for the matched ablation.')
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.sign is not None and args.method!='nnodes':parser.error('--sign/--no-sign is for 2.1')
    if args.sign is None:args.sign=(args.method=='nnodes')
    name=args.method+('-sign' if args.sign else '')
    preset=json.loads(Path('experiments/group2_defaults.json').read_text())[name]
    if args.config is None:args.config=preset['config']
    elif args.sweep:parser.error('Use either --config or --sweep')
    if args.steps is None:args.steps=preset['steps']
    if not (1<=args.horizon<1400 and args.steps>=6 and 1<=args.workers<=12):parser.error('Invalid budget')
    root=args.out or Path('runs')/name/time.strftime('%Y%m%d-%H%M%S')
    cfgs=configs(args.method)
    if not args.sweep:cfgs=[cfgs[args.config]]
    for c in cfgs:c['sign']=args.sign
    prot=dict(protocol_version=1,method=args.method,dataset=str(args.data),sha256=sha(args.data),
              train=BASE['train'] if args.run is None else [args.run],
              validation=BASE['validation'] if args.val is None else [args.val],test=BASE['test'],
              seeds=BASE["seeds"] if args.sweep or args.all_seeds else [args.seed],steps=args.steps,horizon=args.horizon,
              samples_per_record=1400,configs=cfgs,scoring='raw measurements; explicit Euler; matched windows, held torque')
    ids=sum([prot[k] for k in SPLITS],[])
    if len(set(ids))!=len(ids) or min(ids)<0 or max(ids)>=52:parser.error('Split collision or invalid record')
    if args.data==DEFAULT and prot['sha256']!=BASE['data_sha256']:parser.error('Unexpected BIRDy file')
    root.mkdir(exist_ok=args.resume,parents=True)
    if args.resume and json.loads((root/'protocol.json').read_text())!=prot:parser.error('Different protocol')
    dump(root/'protocol.json',prot)
    jobs=[(root,prot,i,s) for i in range(len(cfgs)) for s in prot['seeds']]
    if args.workers>1:
        from multiprocessing import get_context
        with get_context('fork').Pool(args.workers) as pool:pool.starmap(trial,jobs,chunksize=1)
    else:
        for j in jobs:trial(*j)
    pick(root,prot)
    evaluate(root,not args.validation_only)

if __name__=='__main__':main()
