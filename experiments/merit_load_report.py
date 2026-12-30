"""Evaluate the frozen loaded model on held-out records and four other loads."""
import json
from pathlib import Path
import numpy as np
from adapters.merit import Problem, BASE, ROOT
from adapters.merit_load import Loaded, poles, static, ORDER
from adapters.merit_scales import scales
from experiments.merit_calibrate import holds
from experiments.merit_runs import sha, dump, table
from experiments.merit_loaded import scalar, SEEDS

def read(file):
    return json.loads(file.read_text())

def verified(data,out):
    sel=read(out/'selection.json')
    protocol=read(out/'protocol.json')
    for name,digest in {**sel['candidate_sha'],'protocol.json':sel['protocol_sha'],
                        'calibration.json':sel['calibration_sha']}.items():
        if sha(out/name)!=digest:raise ValueError(f'Input changed: {name}')
    for name,digest in {**protocol['sources'],'experiments/merit_loaded.py':protocol['runner']}.items():
        if sha(ROOT/name)!=digest:raise ValueError(f'Source changed: {name}')
    if sha(data)!=protocol['data_sha']:raise ValueError('Dataset changed')
    if min(sel['candidates'],key=lambda x:x['validation']['J'])!=sel['chosen']:
        raise ValueError('Wrong validation selection')
    cal=read(out/'calibration.json')
    return sel,cal

def ape(p):
    idx=[0,2,3,4,5]
    return np.abs(np.asarray(p)[idx]/BASE[idx]-1)*100

def error(p):
    a=ape(p)
    return dict(ape=a.tolist(),mdape=float(np.median(a)))

def modal(rows,e,load):
    if not rows:return None
    y=np.array([[r['decay'],r['freq']] for r in rows])
    z=np.stack([poles(r['q'],e,load) for r in rows])
    return dict(n=len(rows),median_observed=np.median(y,axis=0).tolist(),
                median_model=np.median(z,axis=0).tolist(),median_abs_error=np.median(abs(y-z),axis=0).tolist())

def simple(P,p):
    try:return scalar(P,p)
    except FloatingPointError:return None

def by_load(data,new,cal,load):
    # External check without fitting. Split labels here only select all 10
    # movements of a different mass, no training or validation takes place.
    import tempfile
    from scipy.io import loadmat
    f=Path(data)/f'TUD01_payload_{load}.mat'
    d=loadmat(f,simplify_cells=True)['experimentData']
    ix=np.argsort(d['ExperimentName'])
    y=np.stack(d['OutputData'][ix])
    if not (y.shape==(10,8000,16) and np.allclose(np.asarray(d['Ts'],float),.01)):
        raise ValueError('Unexpected transfer series')
    with tempfile.TemporaryDirectory() as td:
        x=Path(td)/'extra.npz'
        np.savez(x,rep_id=np.asarray(d['ExperimentName'],str)[ix],joint_number=np.arange(1,4),
            strain_order=['eps21','eps22','eps31','eps32'],payload_kg=load/1000.,q=y[:,:,:3],
            dq=y[:,:,3:6],current_A=y[:,:,6:9],strain_um_per_m=y[:,:,9:13],
            split=['train']*6+['val']*2+['test']*2,fs_Hz=100.,time_s=np.arange(8000)*.01)
        results=dict(payload_g=load,source_sha=sha(f))
        for mode,params in [('corrected',new)]:
            # Combine squared residuals and denominators before normalization.
            parts=[]
            for sp in ['train','validation','test']:
                P=Loaded(x,sp,cal)
                m=P.predict(params);parts.append((P.y,m))
            from adapters.merit import spectrum,norm
            y0,m0=(np.concatenate(s,axis=0) for s in zip(*parts))
            delta=m0-y0
            results[mode]=dict(J=norm(delta[:,:,:2])/norm(y0[:,:,:2])+
                norm(spectrum(m0[:,:,4:])-spectrum(y0[:,:,4:]))/norm(spectrum(y0[:,:,4:])),
                rmse_q_rad=float(np.mean(delta[:,1:,:2]**2)**.5),
                rmse_dq_rad_s=float(np.mean(delta[:,1:,2:4]**2)**.5),
                rmse_s_um_m=float(np.mean(delta[:,:,4:]**2)**.5))
        return results

def report(data,out,extra=None):
    sel,cal=verified(data,out)
    p=np.asarray(sel['chosen']['params'])
    summary=dict(selection_sha=sha(out/'selection.json'),report_sha=sha(__file__),
                 corrected=dict(p=dict(zip(ORDER,p)),**error(p)),
                 epsilon=scales(data,p[:6]),intervals={},metrics={},records={},modes={},
                 validation_profiles=[],repeats=[])
    for r in sel['candidates']:
        s=dict(file=r['file'],width=r['width'],seed=r['seed'],p=r['params'][:6],
               **error(r['params']),**r['validation'])
        summary['validation_profiles'].append(s)
    rows=[]
    for split in ['train','validation','test']:
        A=Problem(data,split); B=Loaded(data,split,cal)
        if split=='test':
            cfg=read(out/'protocol.json')
            if set(A.ids)&set(cfg['train']+cfg['validation']):raise ValueError('Overlap')
            if A.ids!=['Rep. 009','Rep. 010']:raise ValueError('Unexpected test set')
        summary['records'][split]=A.ids
        summaries=summary['metrics'][split]={}
        for mode,P,params in [('corrected',B,p)]:
            m=P.scores(params,out/'test_predictions.npz' if split=='test' and mode=='corrected' else None)
            summaries[mode]=m
            if mode=='corrected' and split!='test':
                np.testing.assert_allclose(m['J'],sel['chosen'][split]['J'],atol=1e-10)
            print(split,mode,*[round(m[k],6) for k in ('J','rmse_q_rad','rmse_dq_rad_s','rmse_s_um_m')])
            for label,metric in [('aggregate',m),*m['per_record'].items()]:
                rows.append(dict(split=split,record=label,model=mode,
                                 **{k:v for k,v in metric.items() if isinstance(v,float)}))
        if split!='train':
            obs=holds(data,A)
            summary['modes'][split]=dict(corrected=modal(obs,p[:2],A.payload),
                                        segments=obs)
    reps=[r for r in sel['candidates'] if r['width']==sel['chosen']['width']]
    assert sorted(r['seed'] for r in reps)==SEEDS
    for r in reps:
        b=Loaded(data,'test',cal)
        summary['repeats'].append(dict(seed=r['seed'],p=r['params'][:6],**error(r['params']),**scalar(b,r['params'])))
    summary['mdape_across_seeds']=float(np.median(np.mean([ape(r['params']) for r in reps],axis=0)))
    for h in [100,200,500,8000]:
        A=Problem(data,'test',h);B=Loaded(data,'test',cal,h)
        summary['intervals'][str(h)]=dict(corrected=simple(B,p))
    summary['substeps']={str(k):scalar(Loaded(data,'test',cal,100,k),p) for k in [1,2,4,8]}
    table(out/'metrics.csv',rows)
    dump(out/'test.json',summary)
    if extra:
        transfer=[by_load(extra,p,cal,w) for w in [0,100,300,400]]
        dump(out/'transfer.json',transfer)
    return summary
