"""Nested training sets for the published RV-2SQ standardNoise repeats."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from data.birdy_inputs import inputs, DATA, pose
from adapters import simpler
from multiprocessing import get_context

import os
BASE=Path(os.environ.get('BIRDY_OUT','runs/standard_repeats'))
TRAIN=(0,2,3,4)
VAL=(1,5,6,7)
TEST=tuple(range(44,52))
N=(1,2,4)
SEEDS=(42,43,44)
assert len(set(TRAIN+VAL+TEST))==16
def prepare():
    BASE.mkdir(parents=True,exist_ok=True)
    # Digests of the authors' raw MAT arrays, before repacking. Qd/Qpd are stored
    # once in the NPZ and restored only for checking the original arrays.
    fields=('q_ref','dq_ref','q','dq','tau','r')
    fingerprints=('c53cd8c2dcd0b8','2c3d31a9837241','7aca546b53defb',
                  'cef0261b343a96','ad7fd979440f4f','b5366cae4923d1')
    with np.load(DATA) as d:
        for field,fp in zip(fields,fingerprints):
            v=d[field]
            if field.endswith('_ref'):
                v=np.broadcast_to(v[d['sample_idx']],d['q'].shape)
            if not hashlib.sha256(np.ascontiguousarray(v)).hexdigest().startswith(fp):
                raise ValueError(f"{field} differs from the original BIRDy RV2SQ standardNoise data")
    spec=dict(data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
              task='one fixed reference, different noise realizations, zero-based indices',
              train=TRAIN,validation=VAL,test=TEST,nested_prefixes=N,seeds=SEEDS,
              horizon=12,adam_updates=100,lr=.01,batch=64,rounds=3,budget_per_round=640,
              selection='minimum mean validation angle RMSE over records and seeds per method')
    p=BASE/'protocol.json'
    if p.exists(): assert json.loads(p.read_text())==json.loads(json.dumps(spec))
    else: p.write_text(json.dumps(spec,indent=2)+'\n')

def run_one(key):
    method,n,seed=key
    out=BASE/f'{method}-n{n}-s{seed}'
    out.mkdir(exist_ok=True)
    if (out/'fit.npz').exists():return
    # Preserve the log of an interrupted attempt. The annealer appends to this file.
    old=out/'evaluations.csv'
    if old.exists():old.rename(out/f'incomplete-{time.time_ns()}.csv')
    start=time.monotonic()
    tr=[inputs(method,i) for i in TRAIN[:n]]
    if method=='simpler':
        # The same control sequence and initial state produce a single deterministic replay.
        # Compare it separately to every observed pose, then average the paper's loss.
        from adapters.rv_replay import fast
        result=simpler.fit(tr,None,out,640,seed,replay=fast)
        refs=[simpler.poses(a['r'],a['R']) for a in tr]
        r=np.stack([a['r'] for a in tr]); R=np.stack([a['R'] for a in tr])
        for q in (result['q_before'],result['q_after']):
            pred=pose(q)
            raw=np.mean([simpler.pose_error(simpler.poses(*pred),ref) for ref in refs],axis=0)
            np.testing.assert_allclose(raw,simpler.mean_pose_loss(pred,r,R),rtol=1e-8,atol=1e-12)
        np.testing.assert_allclose(result['best_pose_loss'],raw[0],atol=1e-12,rtol=1e-8)
        np.testing.assert_allclose(fast(tr[0],result['estimate']),result['q_after'],atol=1e-11,rtol=0)
    else:
        from adapters import trajid
        val=[inputs(method,i) for i in VAL]
        result=trajid.fit(tr,val,out,100,seed,pd_only=True,horizon=12,lr=.01)
    assert np.isfinite(result['q_after']).all() and len(result['estimate'])==12
    np.savez(out/'fit.npz',**result,train=TRAIN[:n],validation=VAL,seed=seed,seconds=time.monotonic()-start)
    print('done',key,round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('method',choices=['simpler','trajid'])
    a.add_argument('--workers',type=int,default=1)
    args=a.parse_args()
    if args.workers<1 or (args.workers>1 and args.method=='trajid'):
        a.error('Use one process for MJX and a positive worker count for SIMPLER')
    prepare()
    if args.method=="simpler":
        from adapters.rv_replay import build
        build()
    jobs=[(args.method,n,s) for s in SEEDS for n in N]
    if args.workers>1:
        with get_context('fork').Pool(args.workers) as pool:list(pool.imap_unordered(run_one,jobs))
    else:
        for key in jobs:run_one(key)
