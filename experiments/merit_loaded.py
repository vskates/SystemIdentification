"""Re-estimation for the TUD01 series. Selection is locked before any test scoring."""
import argparse, json, time, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from adapters.merit import Problem, DEFAULT, ROOT, BASE, spectrum, norm
from adapters.merit_load import Loaded, ORDER, poles, static
from adapters.merit_scales import scales
from experiments.merit_calibrate import calibrate, moving, holds
from experiments.merit_runs import evolve, dump, sha

WIDTHS=[.3,.4,.5,.6]
SEEDS=[42,43,44]
FREE=[0,1,2,3,4,5,12,14,15]
BOUNDS=np.array([[5.,50.],[.01,256.],[0,4.],[0,4.],[0,1.8],[0,1.8],[0,.35],[0,1.6],[.005,.15]])
# Scales for the quadratic penalty on departures from the independent train fit.
SCALE=np.array([1.5,15.,.22,.22,.12,.12])
SOURCES=['models/tudor/beam.cpp','models/tudor/loaded.cpp','adapters/merit.py',
         'adapters/merit_load.py','experiments/merit_calibrate.py','experiments/merit_runs.py',
         'adapters/merit_scales.py','models/tudor/modes.cpp']

def sensitivity(data,cal):
    P=Problem(data,'train')
    results=[]
    for f in cal['profiles']:
        rows=[]
        for j,key in enumerate(P.ids):
            use=np.arange(len(P.y))//(P.n//P.h)!=j
            Q=SimpleNamespace(n=P.n,dt=P.dt,y=P.y[use],torque=P.torque[use])
            a=moving(Q,cal['slope_Nm_per_microstrain'][0],0,f['width'])
            rows.append(dict(excluded=key,plus=a['pos'],minus=a['neg'],b=a['b']))
        # Reject a width when a leave-one-trajectory-out dry torque hits the zero constraint.
        results.append(dict(width=f['width'],folds=rows,
                            interior=bool(min(min(a['plus'],a['minus']) for a in rows)>1.e-6)))
    return results

def scalar(P,p):
    return {k:x for k,x in P.scores(p).items() if isinstance(x,float)}

def fit(T,V,f,seed,n,g,workers):
    center=np.asarray(f['p'])
    def full(x):
        p=center.copy(); p[FREE]=x;return p
    vscale=norm(T.y[:,:,2:4]);sscale=norm(T.y[:,:,4:])
    def cost(x):
        p=full(x)
        try:m=T.predict(p)
        except FloatingPointError:return np.inf
        e=m-T.y
        return float(1.5*norm(e[:,:,:2])/T.qscale+.6*norm(spectrum(m[:,:,4:])-T.S)/T.sscale+
                     .15*norm(e[:,:,2:4])/vscale+.2*norm(e[:,:,4:])/sscale+
                     .04*np.sum(((p[:6]-center[:6])/SCALE)**2))
    bounds=BOUNDS.copy()
    # Restrict the search to a superset of every point capable of beating
    # the calibration: the nonnegative penalty alone bounds all 6 distances.
    init=cost(center[FREE])
    r=SCALE*np.sqrt(init/.04)
    bounds[:6,0]=np.maximum(bounds[:6,0],center[:6]-r)
    bounds[:6,1]=np.minimum(bounds[:6,1],center[:6]+r)
    hist=[];t0=time.monotonic()
    def trace(i,X,values,count,accepted):
        hist.append([i,count,float(values.min()),accepted])
        if i%20==0:print('width',f['width'],'seed',seed,'step',i,'best',round(values.min(),6),
                        'sec',round(time.monotonic()-t0,1),flush=True)
    x,c,n_eval=evolve(cost,bounds,n,g,seed,workers,trace)
    if init<c:x,c=center[FREE],init
    p=full(x)
    return dict(width=f['width'],seed=seed,params=p.tolist(),initial_loss=init,loss=c,
                history=hist,bounds=bounds.tolist(),evaluations=n_eval+1,
                train=scalar(T,p),validation=scalar(V,p))

def train(data,out,n,g,workers):
    out.mkdir(exist_ok=True,parents=True)
    if (out/'selection.json').exists() or (out/'test.json').exists():
        raise ValueError('Frozen directory. Use a new --out.')
    T0=Problem(data,'train');V0=Problem(data,'validation')
    protocol=dict(data_sha=sha(data),sources={k:sha(ROOT/k) for k in SOURCES},runner=sha(__file__),
        train=T0.ids,validation=V0.ids,horizon=T0.h,substeps=T0.substeps,params=ORDER,
        free=FREE,population=n,generations=g,seeds=SEEDS,widths=WIDTHS,
        rule='Screen all four widths on training only. Exclude widths whose dry friction hits zero when a training trajectory is omitted. Rank remaining widths by validation J at seed 43. Repeat the winning profile at 42 and 44. Freeze the lowest validation J of all eligible runs.')
    if (out/'protocol.json').exists():
        if json.loads((out/'protocol.json').read_text())!=protocol:raise ValueError('Changed protocol')
    elif any(out.iterdir()):raise ValueError('Use an empty output directory')
    dump(out/'protocol.json',protocol)
    cache=out/'calibration.json'
    if cache.exists():cal=json.loads(cache.read_text())
    else:
        cal=calibrate(data,WIDTHS)
        cal['sensitivity']=sensitivity(data,cal);dump(cache,cal)
    T=Loaded(data,'train',cal);V=Loaded(data,'validation',cal)
    results=[]
    def run(f,seed):
        name='width%02d_seed%d.json'%(round(f['width']*100),seed)
        path=out/name
        if not path.exists():dump(path,fit(T,V,f,seed,n,g,workers))
        r=json.loads(path.read_text())
        results.append(dict(file=name,seed=seed,width=f['width'],train=r['train'],
                            validation=r['validation'],params=r['params']))
        print(name,'validation',r['validation'],'p',r['params'][:6],flush=True)
    for f,chk in zip(cal['profiles'],cal['sensitivity']):
        print(f['width'],'interior',chk['interior'],flush=True)
        if chk['interior']:run(f,43)
    winner=lambda:min(results,key=lambda r:r['validation']['J'])
    chosen=next(f for f in cal['profiles'] if f['width']==winner()['width'])
    for seed in SEEDS:
        if seed!=43:run(chosen,seed)
    selection=dict(chosen=winner(),candidates=results,protocol_sha=sha(out/'protocol.json'),
                   calibration_sha=sha(cache),candidate_sha={r['file']:sha(out/r['file']) for r in results})
    dump(out/'selection.json',selection)
    print('frozen',winner()['file'],flush=True)
