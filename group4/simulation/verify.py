"""Independent check from arrays, CSV and model metadata. Python + NumPy only."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text())
def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1.e-9,atol=2.e-10,equal_nan=False)
def verify(d,only):
    assert __debug__
    suffix='_'+only if only else ''
    summary=load(d/('summary'+suffix+'.json'))
    protocol=load(d/'data/protocol.json')
    root=Path(__file__).resolve().parents[2]
    raw=root/'data/MERIt_TUD01_200g_offline.npz'
    have_raw=raw.exists() and raw.stat().st_size>1024
    if have_raw: assert sha(raw)==protocol['source_sha256']
    p=np.asarray(protocol['p'])
    close(p,load(root/'reference/merit/selection.json')['chosen']['params'])
    sx=np.asarray(protocol['SX'])
    gain=np.asarray(protocol['H'])
    for name,i,j in [('train',0,6),('validation',6,8),('test',8,10)]:
        path=d/'data'/(name+'.npz')
        assert sha(path)==protocol['splits'][name]['sha']
        with np.load(path) as a:
            assert a['x'].shape==((j-i)*80,100,12) and a['u'].shape==((j-i)*80,99,2)
            assert np.isfinite(a['x']).all() and np.isfinite(a['u']).all()
            assert a['rep_id'].tolist()==[f'Rep. {k:03d}' for k in range(i+1,j+1)]
            initial=a['x'][:,0]
        if not have_raw:continue
        with np.load(path) as a,np.load(raw) as src:
            assert set(a.files)=={'rep_id','u','x'} and np.array_equal(a['rep_id'],src['rep_id'][i:j])
            current=src['current_A'][i:j,:,1:].reshape(-1,100,2)
            close(a['u'],(current[:,:99]*[230*.0448,246*.0129])/p[16:])
            assert a['x'].shape==((j-i)*80,100,12) and np.isfinite(a['x']).all()
            initial=a['x'][:,0]
            starts=np.concatenate([src[k][i:j,::100,1:] for k in ('q','dq')],axis=-1).reshape(-1,4)
    assert sha(d/'data/reference.npz')==protocol['reference_sha']
    with np.load(d/'data/reference.npz') as true:
        x=true['x'];r=true['r']
    y=x*sx
    if have_raw:close(y[:,0,[4,5,10,11]],starts)
    # Independent reference, dimensionless forces before the prescribed SR scales.
    expected=np.empty_like(r)
    for k in range(4):
        expected[:,:,k]=-.32*np.tanh(y[:,:99,k]/sx[k])-.12*np.tanh(y[:,:99,k+6]/(.10,.10,.20,.60)[k])
    for k in (4,5):
        expected[:,:,k]=-.32*np.tanh(y[:,:99,k+6]/.18)+.12*np.sin(2*y[:,:99,k])
    close(expected,r)
    with (d/('scores'+suffix+'.csv')).open() as f:
        csv_rows={(z['method'],z['label'],z['split']):z for z in csv.DictReader(f)}
    for m in ['3.1']+([only] if only else ['4.1','4.2','4.3','4.4','4.5']):
        md=d/m
        labels={'base':None}
        if m!='3.1':
            labels=load(md/'frozen.json')
            best=min('AB',key=lambda t:load(md/t/'selection.json')['selected']['score'])
            assert set(labels)=={best,'s42','s44'}
        scores={k:[] for k in ('test','009','010')}
        for l,h in labels.items():
            path=md/l
            if h:
                assert sha(path/'selection.json')==h
                a=load(path/'selection.json')
                assert a['method']==m and a['seed']=={'s42':42,'s44':44}.get(l,43) and a['params']==426
                assert sha(path/'model.pt')==a['model_sha'] and sha(d/'data/protocol.json')==a['protocol']
                close(a['selected']['score'],min(e['score'] for e in load(path/'history.json') if e['stage']!='zero'))
            with np.load(path/'test.npz') as z:
                xp=z['x'];rp=z['r']
            close(xp[:,0],initial)
            assert np.isfinite(xp).all() and np.isfinite(rp).all()
            for s,sel in [('test',slice(None)),('009',slice(80)),('010',slice(80,None))]:
                err=np.einsum('btk,jk->btj',xp[sel,1:]-x[sel,1:],gain)
                rel=np.array([100*np.linalg.norm(rp[sel,:,k]-r[sel,:,k])/np.linalg.norm(r[sel,:,k]) for k in range(6)])
                v=dict(q=np.sqrt(np.mean(err[:,:,:2]**2)),dq=np.sqrt(np.mean(err[:,:,2:4]**2)),
                       s=np.sqrt(np.mean(err[:,:,4:]**2)),E_q=np.linalg.norm(rel[4:])/np.sqrt(2),
                       E_eta=np.linalg.norm(rel[:4])/2,**dict(zip(('F2','M2','F3','M3','Q2','Q3'),rel)))
                for k,number in v.items():close(number,float(csv_rows[m,l,s][k]))
                scores[s].append(v)
        for s,rows in scores.items():
            for k in rows[0]:
                a=[t[k] for t in rows]
                close(np.mean(a),summary[m][s]['mean'][k])
                close(np.std(a,ddof=1) if len(a)>1 else 0.,summary[m][s]['sd'][k])
        print(m,'verified',len(labels),'runs',*[round(summary[m]['test']['mean'][k],6) for k in ['E_q','E_eta','q','dq','s']])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest',type=Path)
    ap.add_argument('--only',choices=['4.1','4.2','4.3','4.4','4.5'])
    a=ap.parse_args()
    verify(a.dest,a.only)
