"""Differentiable RV-2SQ dynamics. Beta order is defined by Regressor_Beta_RV2SQ.m."""
import ctypes as ct
import hashlib, os, subprocess
from pathlib import Path
import numpy as np
import torch

SRC=Path(__file__).resolve().with_name('rv2_batch.c')
ROOT=SRC.parents[1]
MODEL=ROOT/'models/rv2sq'
CODE=MODEL/'rv2_eval.c'
key=hashlib.sha256(CODE.read_bytes()+SRC.read_bytes()).hexdigest()[:16]
lib=ROOT/'.deps'/f'rv2_{key}.so'
if not lib.exists():
    lib.parent.mkdir(exist_ok=True)
    tmp=lib.with_suffix(f'.{os.getpid()}.so')
    subprocess.run(['cc','-O2','-fPIC','-shared',str(SRC),'-lm','-o',str(tmp)],check=True)
    tmp.replace(lib)
_batch=ct.CDLL(str(lib)).batch
_batch.argtypes=[ct.c_int,ct.c_int]+5*[ct.c_void_p]
_batch.restype=None
FC=[39,46,38,36,35,37]
FV=[48,34,50,51,47,49]
INERTIA=[i for i in range(52) if i not in FC+FV]
TRUTH=torch.tensor(np.loadtxt(MODEL/'beta.txt'),dtype=torch.double)
assert TRUTH.shape==(52,) and len(INERTIA)==40

def _call(op,x,u,p,adj=None):
    n=len(x)
    assert x.shape==(n,12) and u.shape==(n,6) and p.shape==(52,)
    if adj is not None:assert adj.shape==(n,6)
    args=[t.contiguous() for t in (x,u,p) + ((adj,) if adj is not None else ())]
    assert all(t.device.type=='cpu' and t.dtype==torch.float64 for t in args)
    out=x.new_empty((n,70 if op==1 else 6))
    _batch(op,n,*[t.data_ptr() for t in args[:3]],args[3].data_ptr() if adj is not None else None,out.data_ptr())
    return out

class _Step(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,u,p):
        ctx.save_for_backward(x,u,p)
        return _call(0,x,u,p)
    @staticmethod
    def backward(ctx,grad):
        g=_call(1,*ctx.saved_tensors,grad)
        return g[:,:12],g[:,12:18],g[:,18:].sum(0)

def acceleration(x,u,p):
    return _Step.apply(x,u,p)

def mass_mul(x,a,p):
    return _call(2,x,a,p)

