"""Adapter for TUD01. One observation: q2,q3,dq2,dq3,s21,s22,s31,s32."""
import ctypes as C
import hashlib
import os
from pathlib import Path
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/'data/MERIt_TUD01_200g_offline.npz'
NAMES = ['EI_Nm2','kd_Ns_m2','tc2_plus_Nm','tc2_minus_Nm','tc3_plus_Nm','tc3_minus_Nm']
# SI, gear-output reference. kd=1 is a starting assumption, not measured truth.
BASE = np.array([200e9*.015*.004**3/12, 1., 230*.00334,230*.00115,246*.00149,246*.00240])
BOUNDS = np.array([[5.,50.],[0.,16.],[0.,4.],[0.,4.],[0.,1.8],[0.,1.8]])
SPLITS = ['train','validation','test']
F64 = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')

def compile_model():
    src=ROOT/'models/tudor/beam.cpp'
    key=hashlib.sha256(src.read_bytes()+os.uname().machine.encode()).hexdigest()[:16]
    lib=ROOT/'.deps'/('tudor-'+key+'.so')
    if not lib.exists():
        lib.parent.mkdir(exist_ok=True)
        tmp=lib.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run([os.environ.get('CXX','g++'),'-O3','-march=native','-std=c++17',
                        '-fPIC','-shared',str(src),'-o',str(tmp)],check=True)
        tmp.replace(lib)
    fn=C.CDLL(str(lib)).rollout
    fn.restype=C.c_int
    fn.argtypes=[C.c_int]*3+[C.c_double]*2+[F64]*4
    return fn

def inputs(data,split):
    with np.load(data,allow_pickle=False) as d:
        labels=np.where(d['split']=='val','validation',d['split'])
        assert set(labels)==set(SPLITS) and len(set(d['rep_id']))==len(labels)
        assert list(d['joint_number'])==[1,2,3]
        assert list(d['strain_order'])==['eps21','eps22','eps31','eps32']
        idx=(labels==split)
        fs=float(d['fs_Hz'])
        if fs<=0 or not np.allclose(np.diff(d['time_s']),1/fs): raise ValueError('Sampling period')
        y=np.concatenate([d['q'][idx,:,1:],d['dq'][idx,:,1:],d['strain_um_per_m'][idx]],axis=2)
        u=d['current_A'][idx,:,1:]*np.array([230*.0448,246*.0129])
        if not (np.isfinite(u).all() and np.isfinite(y).all()): raise ValueError('Nonfinite recording')
        return d['rep_id'][idx].tolist(),y,u,1/fs,float(d['payload_kg'])

def spectrum(s):
    # One-sided transform, magnitudes per channel and window, frequencies in ascending order.
    return np.abs(np.fft.rfft(s-s.mean(axis=1,keepdims=True),axis=1))

def norm(x):
    return float(np.sqrt(np.sum(x*x)))

class Problem:
    def __init__(self,data,split,horizon=100,substeps=2):
        ids,y,u,self.dt,self.payload=inputs(data,split)
        self.ids=ids
        n=self.n=y.shape[1]
        h=self.h=horizon or n
        if h<3 or n%h or substeps<1: raise ValueError('Window must divide record length, substeps >= 1')
        self.y=np.ascontiguousarray(y.reshape(-1,h,8))
        self.init=np.ascontiguousarray(self.y[:,0,:4])
        self.torque=np.ascontiguousarray(u.reshape(-1,h,2))
        self.substeps=substeps
        self.S=spectrum(self.y[:,:,4:])
        self.qscale=norm(self.y[:,:,:2])
        self.sscale=norm(self.S)
        if min(self.qscale,self.sscale)<=0: raise ValueError('Empty reference')
        self.fn=compile_model()

    def predict(self,p):
        p=np.ascontiguousarray(p,dtype=float)
        if p.shape!=(6,) or not np.isfinite(p).all() or p[0]<=0 or np.min(p[1:])<0:
            raise ValueError('Expected six admissible parameters')
        model=np.empty_like(self.y)
        if self.fn(len(self.y),self.h,self.substeps,self.dt,self.payload,p,self.init,self.torque,model):
            raise FloatingPointError('Unstable rollout')
        return model

    def objective(self,p):
        try:
            model=self.predict(p)
        except FloatingPointError:
            return np.inf
        return norm(model[:,:,:2]-self.y[:,:,:2])/self.qscale+norm(spectrum(model[:,:,4:])-self.S)/self.sscale

    def scores(self,p,output=None):
        m=self.predict(p)
        if output is not None:
            np.savez_compressed(output,rep_id=self.ids,p=p,model=m.reshape(-1,self.n,8),horizon=self.h,
                columns=['q2','q3','dq2','dq3','s21','s22','s31','s32'])
        A=spectrum(m[:,:,4:])
        def row(idx):
            err=m[idx]-self.y[idx]
            # Do not count the exactly initialized q,dq sample as a forecast.
            def rmse(a):return float(np.sqrt(np.mean(a*a)))
            eq=norm(err[:,:,:2])/norm(self.y[idx,:,:2])
            es=norm(A[idx]-self.S[idx])/norm(self.S[idx])
            return dict(J=eq+es,rel_q=eq,rel_S=es,rmse_q_rad=rmse(err[:,1:,:2]),
                        rmse_dq_rad_s=rmse(err[:,1:,2:4]),rmse_s_um_m=rmse(err[:,:,4:]),
                        rmse_channels=[rmse(err[:,1 if j<4 else 0:,j]) for j in range(8)])
        n=self.n//self.h
        return dict(**row(slice(None)),per_record={name:row(slice(i*n,(i+1)*n)) for i,name in enumerate(self.ids)})
