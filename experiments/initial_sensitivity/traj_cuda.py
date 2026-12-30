import os
"""Equivalent batched analytic gradient for the same Adam schedule, 64x12 window data and validation."""
from pathlib import Path
import numpy as np, ctypes as C,time,sys
here=Path(__file__).resolve().parent
out=Path(os.environ.get('SPAN_WORK','runs/initial_sensitivity'))
z=dict(np.load(here/'starts.npz'))
data=np.load('data/rv2sq_standard.npz')
q,v=data['q'],data['dq']
sched=dict(np.load(out/'schedule.npz'))
lib=C.CDLL(str(here/'rv_cuda.so'))
ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
idx=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
lib.init.argtypes=[C.c_int,ptr,ptr,idx]
lib.compute.argtypes=[C.c_int,ptr,idx,idx,C.c_int,ptr]
def setup(n):
    assert np.diff(data['sample_idx']).max()<=36
    assert not lib.init(n,np.ascontiguousarray(np.concatenate([q,v],axis=2)),np.ascontiguousarray(np.c_[data['q_ref'],data['dq_ref']]),data['sample_idx'].astype(np.int32))
def run(ids,epochs,check=False):
    base=.8*z['g']
    w=np.log(z['g0'][ids%25]/base)
    m=v=0
    history=[]
    start=time.time()
    tr=np.empty((13,len(ids),64))
    val=np.empty((len(ids),64))
    for k in range(1,epochs+1):
        assert not lib.compute(len(ids),base*np.exp(w),ids,sched['train'][k-1].astype(np.int32),0,tr)
        g=tr[1:].mean(-1).T
        m=.9*m+.1*g;v=.999*v+.001*g*g
        w=w-.01*(m/(1-.9**k))/(np.sqrt(v/(1-.999**k))+1e-8)
        assert not lib.compute(len(ids),base*np.exp(w),ids,sched['val'].astype(np.int32),1,val)
        history.append(np.c_[val.mean(-1),tr[0].mean(-1),w])
        if k in (1,2,5,10,25,50,75,100):
            print(ids[0],k,round(time.time()-start,3),val.mean(),flush=True)
    h=np.array(history)
    assert np.isfinite(h).all()
    ix=h[:,:,0].argmin(0)
    return dict(ids=ids,est=base*np.exp(h[ix,np.arange(len(ids)),2:]),best=ix+1,history=h[:,:,:2])
if __name__=='__main__':
    size,epochs,begin,end=map(int,sys.argv[1:])
    setup(size)
    for i in range(begin,end,size):
        f=out/f'gpu_{i:04d}_{size}.npz'
        if f.exists():continue
        r=run(np.arange(i,min(i+size,end),dtype=np.int32),epochs)
        if i==0:
            ref=np.load(out/'traj_0000_100.npz')
            print('max loss delta',abs(r['history'][:,:100]-ref['history'][:epochs]).max())
            np.testing.assert_allclose(r['history'][:,:100],ref['history'][:epochs],rtol=1.e-6,atol=1.e-14)
            if epochs==100:
                print('max fit delta',abs(r['est'][:100]/ref['est']-1).max())
                np.testing.assert_array_equal(r['best'][:100],ref['best'])
                np.testing.assert_allclose(r['est'][:100],ref['est'],rtol=1.e-6)
        if epochs==100:np.savez(f,**r)
