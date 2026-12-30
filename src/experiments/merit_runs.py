"""Group 3.1: bounded DE/rand/1/exp with a frozen train / validation / test split."""
import csv, hashlib, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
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
