import os
"""Accelerated BIRDy DIDIM on RV2SQ. WLS, RK1 and decimate=4 as in adapters/didim.m."""
import sys,time,ctypes,os
from pathlib import Path
import numpy as np
from scipy import linalg as la,signal
import xml.etree.ElementTree as ET
from multiprocessing import get_context
from scipy.io import loadmat
here=Path(__file__).resolve().parent
repo=here.parents[1]
out=Path(os.environ.get('SPAN_WORK',here/'runs/initial_sensitivity'))
data=np.load(os.environ.get('BIRDY_FILE',repo/'data/rv2sq_standard.npz'))
qr,vr=np.ascontiguousarray(data['q_ref']),np.ascontiguousarray(data['dq_ref'])
grid=np.loadtxt(here/'grid.txt')-1
assert len(grid)==1401 and grid[-1]==50000 and grid[0]==0
z=dict(np.load(here/'starts.npz'))
xml=ET.parse(repo/'models/rv2sq/rv2sq.xml')
def arr(el,field):return np.fromstring(el.get(field),sep=' ')
gains=np.r_[z['g'],arr(xml.find(".//numeric[@name='Ktau']"),'data')]
joints=xml.findall('.//body/joint')
lim=np.array([arr(j,'range') for j in joints]+[arr(j,'ctrlrange') for j in xml.findall('.//actuator/velocity')]+[arr(j,'actuatorfrcrange') for j in joints])
assert lim.shape==(18,2)
fn=ctypes.CDLL(str(here/'libdidim.so')).replay
fn.argtypes=[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]*8+[ctypes.c_int]
fn.restype=None
def replay(p,reg=False):
    pred=np.empty((1401,6))
    W=np.empty((1301,52,6)) if reg else np.empty(1)
    fn(np.ascontiguousarray(p),qr,vr,grid,gains,lim,pred,W,int(reg))
    return (pred,W) if reg else pred
b,a=signal.cheby1(8,.05,.8/4)
def decimate(x):
    return signal.filtfilt(b,a,x,axis=0,padlen=24)[::4]
T=np.stack([decimate(t[50:-50]).ravel() for t in data['tau']])
Q=data['q']
def solve(W,t):
    return la.lstsq(W,t,lapack_driver='gelsy',check_finite=False)[0]
def WLS(W,t):
    weights=[]
    for i in range(6):
        w=W[i::6];y=t[i::6]
        R=la.qr(w,mode='r',check_finite=False)[0]
        u=w[:,np.abs(np.diag(R))>=1]
        weights.append(np.sqrt(len(u)-u.shape[1])/la.norm(y-u@solve(u,y)))
    wt=np.tile(weights,len(t)//6)
    return solve(W*wt[:,None],t*wt)
def fit(j,p):
    t=T[j];hist=[p];res=1
    for _ in range(9):
        pred,w=replay(p,True)
        W=decimate(w).transpose(0,2,1).reshape(-1,52)
        pn=WLS(W,t)
        r=la.norm(t-W@pn)
        hist.append(pn)
        with np.errstate(divide='ignore',invalid='ignore'):
            if abs(r-res)/res<.025 or np.nanmax(abs((pn-p)/p))<.025:break
        p,res=pn,r
    return np.array(hist)
def run(s):
    f=out/f'didim_{s:02d}.npz'
    if f.exists():return
    p0=z['p0'][s];start=time.time()
    before=replay(p0)
    est=[];errs=[];steps=[];err0=np.sqrt(((Q-before)**2).mean((1,2)))
    for j in range(52):
        hist=fit(j,p0)
        if not np.isfinite(hist).all():raise ValueError((s,j))
        est.append(hist[-1]);steps.append(len(hist)-1)
        pred=replay(hist[-1])
        errs.append(np.sqrt(((Q-pred)**2).mean((1,2))))
        if j in [0,25,51]:print('didim',s,j,len(hist)-1,round(time.time()-start,1),flush=True)
    np.savez(f,est=est,steps=steps,err0=err0,err=errs)
if __name__=='__main__':
    if len(sys.argv)==1:
        ref=loadmat(repo/'reference/birdy/didim-final/estimate.mat')
        x=ref['initial'].ravel();y=ref['estimate'].ravel()
        for i,k in enumerate([x,y]):
            print('dq_max',np.max(abs(replay(k)-ref['pred'][:,:,i])))
        t=time.time();hist=fit(0,x)
        print('time',time.time()-t,'steps',len(hist)-1)
        for u,v in zip(hist,ref['history'].T):print('inf',np.max(abs(u-v)),'relative',la.norm(u-v)/la.norm(v))
    else:
        with get_context('fork').Pool(int(sys.argv[1])) as pool:
            list(pool.imap_unordered(run,range(25)))
