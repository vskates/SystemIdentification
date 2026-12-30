"""Group 3.1: bounded DE/rand/1/exp with a frozen train / validation / test split."""
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from adapters.merit import Problem, NAMES, BASE, BOUNDS, DEFAULT, SPLITS, ROOT

from adapters.merit_scales import scales

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    tmp.replace(path)

def table(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)

def evolve(fn,bounds,pop,steps,seed,workers,callback=None):
    """Distinct parents, circular contiguous block, reject inadmissible trials."""
    rng=np.random.default_rng(seed)
    lo,hi=np.asarray(bounds).T
    X=rng.uniform(lo,hi,(pop,len(lo)))
    ids=np.arange(pop)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        value=np.array(list(pool.map(fn,X)))
        if not np.isfinite(value).any(): raise ValueError('All candidates unstable')
        count=pop
        if callback:callback(0,X,value,count,0)
        for k in range(1,steps+1):
            # Diagonal is excluded, no replacement.
            keys=rng.random((pop,pop))
            keys[ids,ids]=2
            a,b,c=np.argsort(keys,axis=1)[:,:3].T
            mutant=X[a]+.5*(X[b]-X[c])
            start=rng.integers(len(lo),size=pop)
            length=np.minimum(rng.geometric(.2,size=pop),len(lo))
            mask=(np.arange(len(lo))-start[:,None])%len(lo)<length[:,None]
            trial=np.where(mask,mutant,X)
            valid=((trial>=lo)&(trial<=hi)).all(axis=1)
            score=np.full(pop,np.inf)
            score[valid]=list(pool.map(fn,trial[valid]))
            count+=int(valid.sum())
            better=score<value
            X[better]=trial[better]; value[better]=score[better]
            if callback:callback(k,X,value,count,int(better.sum()))
    i=value.argmin()
    return X[i].copy(),float(value[i]),count

def train(args):
    out=args.out
    if out.exists() and any(out.iterdir()):raise SystemExit(f'Use a fresh --out: {out}')
    out.mkdir(exist_ok=True,parents=True)
    data=args.data.resolve()
    pr=Problem(data,'train',args.horizon,args.substeps)
    with np.load(data,allow_pickle=False) as d:
        splits={s:d['rep_id'][d['split']==('val' if s=='validation' else s)].tolist() for s in SPLITS}
        source=str(d['source_file'])
    bounds=BOUNDS.copy()
    bounds[1,1]=args.kd_max
    protocol=dict(method='3.1',robot='TUDOR',file=data.name,sha256=sha(data),source=source,
        split=splits,horizon=pr.h,substeps=args.substeps,dt=pr.dt,payload=pr.payload,
        steps=args.steps,population=args.population,seed=args.seed,workers=args.workers,
        algorithm='DE/rand/1/exp',F=.5,CR=.8,domain='reject',bounds=bounds.tolist(),
        names=NAMES,baseline=BASE.tolist(),model_sha256=sha(ROOT/'models/tudor/beam.cpp'),
        adapter_sha256=sha(ROOT/'adapters/merit.py'),runner_sha256=sha(__file__),
        modes_sha256=sha(ROOT/'models/tudor/modes.cpp'),scales_sha256=sha(ROOT/'adapters/merit_scales.py'),
        metrics='per-window centered rFFT magnitudes; global relative L2 norms; SI and microstrain')
    dump(out/'protocol.json',protocol)
    hist=[]
    t0=time.monotonic()
    def trace(k,x,val,count,accepted):
        best=val.argmin()
        row=dict(generation=k,evaluations=count,best=float(val[best]),accepted=accepted,
                 seconds=round(time.monotonic()-t0,3),**dict(zip(NAMES,x[best].tolist())))
        hist.append(row)
        if k%10==0 or k==args.steps:
            table(out/'history.csv',hist)
            print(k,'train J',round(row['best'],7), 'seconds',row['seconds'],flush=True)
    p,cost,n=evolve(pr.objective,bounds,args.population,args.steps,args.seed,args.workers,trace)
    result=dict(estimate=p.tolist(),train_J=cost,evaluations=n,seconds=hist[-1]['seconds'])
    dump(out/'parameters.json',result)
    print(dict(zip(NAMES,p.tolist())),flush=True)
    return score(out,data,not args.validation_only)

def score(out,data,test=False):
    cfg=json.loads((out/'protocol.json').read_text())
    if data is None:data=ROOT/'data'/cfg['file']
    if sha(data)!=cfg['sha256']:raise ValueError('Dataset mismatch')
    if cfg['model_sha256']!=sha(ROOT/'models/tudor/beam.cpp') or cfg['adapter_sha256']!=sha(ROOT/'adapters/merit.py'):
        raise ValueError('Changed dynamics or adapter. Use the original source revision.')
    p=json.loads((out/'parameters.json').read_text())['estimate']
    if 'modes_sha256' in cfg and (sha(ROOT/'models/tudor/modes.cpp')!=cfg['modes_sha256'] or
                                    sha(ROOT/'adapters/merit_scales.py')!=cfg['scales_sha256']):
        raise ValueError('Changed time-scale convention')
    ts=scales(data,p)
    dump(out/'timescales.json',ts)
    print('epsilon',ts['epsilon'])
    rows=[]; details=[]
    for split in SPLITS[:3 if test else 2]:
        pr=Problem(data,split,cfg['horizon'],cfg['substeps'])
        assert pr.ids==cfg['split'][split]
        for stage,params in [('initial',BASE),('fit',p)]:
            m=pr.scores(params,out/f'{split}_predictions.npz' if stage=='fit' else None)
            meta=dict(run=out.name,seed=cfg['seed'],horizon=pr.h,split=split,stage=stage)
            dump(out/f'{split}_{stage}.json',m)
            rows.append(dict(**meta,**{k:v for k,v in m.items() if isinstance(v,float)}))
            for rep,r in m['per_record'].items():
                details.append(dict(**meta,record=rep,**{k:v for k,v in r.items() if isinstance(v,float)}))
            print(split, stage, 'J, q, dq, s:',*(round(m[k],6) for k in ('J','rmse_q_rad','rmse_dq_rad_s','rmse_s_um_m')))
    table(out/('metrics.csv' if test else 'validation_metrics.csv'),rows)
    table(out/('records.csv' if test else 'validation_records.csv'),details)
    return rows

def compare():
    ap=argparse.ArgumentParser()
    ap.add_argument('runs',type=Path,nargs='+')
    ap.add_argument('--test',action='store_true',help='Score frozen parameters on the test split')
    ap.add_argument('--csv',type=Path)
    ap.add_argument('--data',type=Path)
    args=ap.parse_args()
    rows=[]
    for folder in args.runs:
        print(folder)
        if args.test:rows.extend(score(folder,args.data,True))
        else:
            f=folder/'metrics.csv'
            if not f.exists():f=folder/'validation_metrics.csv'
            with open(f) as stream:
                for r in csv.DictReader(stream):
                    rows.append(r);print(r['split'],r['stage'],r['J'])
    if args.csv:table(args.csv,rows)

if __name__=='__main__':
    if sys.argv[1:2]==['--compare']:
        sys.argv.pop(1);compare();sys.exit()
    ap=argparse.ArgumentParser(description=__doc__)
    # Keep accepting the former number in saved commands.
    ap.add_argument('method', type=lambda name: '3.1' if name == '3.2' else name,
                    choices=['merit','3.1'])
    ap.add_argument('--data',type=Path,default=DEFAULT)
    ap.add_argument('--out',type=Path,default=Path('runs/merit31'))
    ap.add_argument('--kd-max',type=float,default=256.,help='Upper search limit for distributed damping')
    ap.add_argument('--population',type=int,default=100)
    ap.add_argument('--steps',type=int,default=100,help='DE generations')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--workers',type=int,default=min(8,os.cpu_count() or 1))
    ap.add_argument('--horizon',type=int,default=100,help='Samples per nonoverlapping window, 0 for entire record')
    ap.add_argument('--substeps',type=int,default=2)
    ap.add_argument('--validation-only',action='store_true')
    ap.add_argument('--sweep',action='store_true')
    args=ap.parse_args()
    if not np.isfinite(args.kd_max) or args.kd_max<=0:ap.error('Invalid kd bound')
    if args.population<4 or args.steps<1 or args.workers<1:ap.error('population >= 4, steps and workers positive')
    if args.sweep:
        out=args.out
        for seed in range(args.seed,args.seed+3):
            args.out=out/f'seed{seed}';args.seed=seed;train(args)
    else:train(args)
