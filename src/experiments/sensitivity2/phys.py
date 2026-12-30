from pathlib import Path
import ctypes as C,time
import torch,numpy as np
here=Path(__file__).resolve().parent
call=C.CDLL(str(here/'ops.so')).batch
call.argtypes=[C.c_void_p]+[C.c_int]*3+[C.c_void_p]*5
call.restype=C.c_int
def invoke(mode,x,u,p,adj=None):
    B,n,_=x.shape
    x=x.contiguous();u=u.contiguous();p=p.contiguous()
    if adj is not None:adj=adj.contiguous()
    out=x.new_empty((B,n,70 if mode==1 else 6))
    assert x.dtype==u.dtype==p.dtype==torch.float64 and p.shape==(B,52) and u.shape==(B,n,6)
    ret=call(torch.cuda.current_stream().cuda_stream,mode,B*n,n,x.data_ptr(),u.data_ptr(),p.data_ptr(),adj.data_ptr() if adj is not None else None,out.data_ptr())
    if ret: raise RuntimeError(ret)
    return out
class Dyn(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,u,p):
        ctx.save_for_backward(x,u,p)
        return invoke(0,x,u,p)
    @staticmethod
    def backward(ctx,adj):
        r=invoke(1,*ctx.saved_tensors,adj)
        return r[:,:,:12],r[:,:,12:18],r[:,:,18:].sum(1)
def dyn(x,u,p):return Dyn.apply(x,u,p)
