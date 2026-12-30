"""Independent audit of saved MERIt results. Requires only NumPy, never loads PyTorch."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'runs/merit4_200g'
REF = ROOT/'reference/merit'
DATA = ROOT/'data/MERIt_TUD01_200g_offline.npz'

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def close(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-10,atol=2e-10,equal_nan=False)

def center(a):
    return a - np.mean(a,axis=1,keepdims=True)

def spectrum(a):
    return np.abs(np.fft.rfft(center(a),axis=1))

def scores(pred,ref):
    p,t=(a.reshape(-1,100,8) for a in (pred,ref))
    e=p-t
    def rms(x):return np.sqrt(np.mean(np.square(x)))
    j=rms(e[:,:,:2])/rms(t[:,:,:2])
    j+=rms(spectrum(p[:,:,4:])-spectrum(t[:,:,4:]))/rms(spectrum(t[:,:,4:]))
    return dict(q=rms(e[:,1:,:2]),dq=rms(e[:,1:,2:4]),s=rms(e[:,:,4:]),
                s_future=rms(e[:,1:,4:]),ac_pct=100*rms(center(e[:,:,4:]))/rms(center(t[:,:,4:])),J=j)

assert __debug__, "Run without -O"
with np.load(DATA) as d:
    assert d['split'].tolist()==['train']*6+['val']*2+['test']*2
    ids=d['rep_id'].tolist()
    truth=np.concatenate((d['q'][8:,:,1:],d['dq'][8:,:,1:],d['strain_um_per_m'][8:]),axis=2)
params=read(REF/'selection.json')['chosen']['params']
data_sha=sha(DATA)
summary=read(OUT/'summary.json')
with (OUT/'summary.csv').open() as f:
    table={(r['method'],r['split'],r['metric']):r for r in csv.DictReader(f)}
for method in summary:
    path=OUT/method
    labels={'':None}
    if method!='3.1':
        labels=read(path/'frozen.json')
        winner=min('AB',key=lambda l:read(path/l/'selection.json')['validation']['score'])
        assert winner==(path/'winner').read_text().strip()==summary[method]['winner']
        assert set(labels)=={winner,'s42','s44'}
    rows={key:[] for key in ['test']+ids[8:]}
    for label,signature in labels.items():
        folder=path/label
        if signature:
            spec=read(folder/'selection.json')
            assert sha(folder/'selection.json')==signature
            assert spec['count']==414 and spec['method']==method and spec['data_sha']==data_sha
            assert spec['train_ids']==ids[:6] and spec['val_ids']==ids[6:8]
            assert spec['model_sha']==sha(folder/'model.pt') and spec['physical_params']==params
            assert spec['seed']=={'s42':42,'s44':44}.get(label,43) and spec['selected']['stage']!='zero'
        with np.load(folder/'predictions.npz') as raw:
            assert raw['rep_id'].tolist()==ids[8:] and int(raw['horizon'])==100
            pred=raw['model']
        assert pred.shape==truth.shape==(2,8000,8) and np.isfinite(pred).all()
        close(pred[:,::100,:4],truth[:,::100,:4])
        if method=='3.1' and (REF/'test_predictions.npz').exists():
            with np.load(REF/'test_predictions.npz') as old:
                close(pred,old['model'])
        saved=read(folder/'test.json')
        for key in rows:
            loc=slice(None) if key=='test' else ids[8:].index(key)
            line=scores(pred[loc],truth[loc])
            record=saved['metrics'] if key=='test' else saved['records'][key]
            for k,val in line.items():close(val,record[k])
            rows[key].append(line)
    for key,values in rows.items():
        for k in values[0]:
            arr=[v[k] for v in values]
            for stat,val in dict(mean=np.mean(arr),min=min(arr),max=max(arr),
                                 sd=np.std(arr,ddof=1) if len(arr)>1 else 0.).items():
                close(val,summary[method][key][stat][k])
                close(val,float(table[method,key,k][stat]))
    print(method,len(labels),'OK',*[round(np.mean([v[k] for v in rows['test']]),6) for k in ('q','dq','s','ac_pct')])
