"""Operational time-scale ratio on fixed training data. No extra fitted parameter."""
import ctypes as C
import hashlib
import os
import subprocess
import numpy as np
from adapters.merit import F64, ROOT, inputs

def matrices(q,p,payload):
    src=ROOT/'models/tudor/modes.cpp'
    digest=hashlib.sha256(src.read_bytes()+src.with_name('beam.cpp').read_bytes()+os.uname().machine.encode())
    lib=ROOT/'.deps'/('modes-'+digest.hexdigest()[:16]+'.so')
    if not lib.exists():
        lib.parent.mkdir(exist_ok=True)
        tmp=lib.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run([os.environ.get('CXX','g++'),'-O3','-march=native','-std=c++17',
                        '-fPIC','-shared',str(src),'-o',str(tmp)],check=True)
        tmp.replace(lib)
    fn=C.CDLL(str(lib)).elastic_matrices
    fn.restype=None
    fn.argtypes=[C.c_int,C.c_double]+[F64]*4
    q=np.ascontiguousarray(q,dtype=float).reshape(-1,2)
    p=np.ascontiguousarray(p,dtype=float)
    if p.shape!=(6,) or not np.isfinite(p).all() or p[0]<=0:raise ValueError('Parameters')
    M=np.empty((len(q),4,4)); K=np.empty((4,4))
    fn(len(q),payload,p,q,M,K)
    return M,K

def scales(data,p):
    ids,y,_,_,payload=inputs(data,'train')
    q=y[:,:,:2];dq=y[:,:,2:4]
    centered=q-q.mean(axis=1,keepdims=True)
    if np.sum(centered**2)<=0 or np.sum(dq**2)<=0:raise ValueError('No joint motion')
    slow=float(np.sqrt(np.sum(dq**2)/np.sum(centered**2)))
    M,K=matrices(q,p,payload)
    # K=L L^T. Largest eigenvalue of L^-1 M L^-T equals 1/omega_1^2.
    inv=np.linalg.inv(np.linalg.cholesky(K))
    eig=np.linalg.eigvalsh(inv@M@inv.T)
    if not np.all(eig>0):raise ValueError('Nonpositive eigenvalue')
    first=1/np.sqrt(eig[:,-1])
    i=int(first.argmin()); a,b=divmod(i,q.shape[1])
    fast=float(first[i])
    return dict(epsilon=slow/fast,omega_s_rad_s=slow,omega_f_rad_s=fast,
                f_s_Hz=slow/(2*np.pi),f_f_Hz=fast/(2*np.pi),
                f1_max_Hz=float(first.max()/(2*np.pi)),minimum_at=[ids[a],b],
                split='train',configuration_count=len(first),
                definition='RMS angular speed / RMS centered joint angle, divided by the lowest undamped clamped-joint bending frequency at zero deflection. Full training records, no time windows.')
