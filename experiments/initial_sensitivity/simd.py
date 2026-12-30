import os,sys,ctypes as C,numpy as np, time
from pathlib import Path
here=Path(__file__).resolve().parent
repo=here.parents[1]
sys.path.insert(0,str(repo))
from data.birdy_inputs import pose
z=dict(np.load(here/'starts.npz'))
data=np.load(os.environ.get('BIRDY_FILE',repo/'data/rv2sq_standard.npz'))
qr,vr,r,R=[np.ascontiguousarray(data[k]) for k in ('q_ref','dq_ref','r','R')]
grid=data['sample_idx'].astype(np.int32)
ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
idx=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
lib=C.CDLL(str(here/'replay.so'))
lib.rollout.argtypes=[C.c_int,ptr,ptr,ptr,idx,ptr]
lib.rollout.restype=None
lib.pose_errors.argtypes=[C.c_int,idx,ptr,ptr,ptr,ptr,ptr]
lib.pose_errors.restype=None
def run(p):
    p=np.ascontiguousarray(np.atleast_2d(p))
    assert p.shape[1]==12
    y=np.empty((len(p),1401,6))
    lib.rollout(len(p),p,qr,vr,grid,y)
    assert np.isfinite(y).all()
    return y
def errors(p,ii):
    pred=run(p)
    r0,R0=pose(pred)
    vals=np.empty(ii.size)
    lib.pose_errors(ii.size,np.ascontiguousarray(ii,dtype=np.int32),np.ascontiguousarray(r0),np.ascontiguousarray(R0),r,R,vals)
    return vals
if __name__=='__main__':
    a=np.loadtxt(here/'runs/standard_repeats/simpler-n1-s42/evaluations.csv',delimiter=',')[::80]
    t=time.time();loss=errors(a[:,3:],np.repeat(np.arange(len(a)),52))[::52]
    print('elapsed',time.time()-t,'max error',abs(loss-a[:,0]).max(),loss[:3],a[:3,0])
    np.testing.assert_allclose(loss,a[:,0],rtol=1.e-7,atol=1.e-12)
