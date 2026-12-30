from phys import here,torch,C
call=C.CDLL(str(here/'narrow.so')).nn
call.argtypes=[C.c_void_p]+[C.c_int]*3+[C.c_void_p]*8
call.restype=C.c_int
def launch(op,x,*args):
    B,n,_=x.shape
    assert x.is_contiguous() and all(a is None or a.is_contiguous() for a in args)
    err=call(torch.cuda.current_stream().cuda_stream,op,B,n,x.data_ptr(),*[a.data_ptr() if a is not None else None for a in args])
    if err:raise RuntimeError(err)
class Narrow(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,b,v,off):
        y=torch.empty_like(x);gx=torch.empty_like(x)
        launch(0,x,w,b,v,off,y,gx,None)
        ctx.save_for_backward(x,w,b,v,gx)
        return y
    @staticmethod
    def backward(ctx,grad):
        x,w,b,v,gx=ctx.saved_tensors
        assert x.shape[1]<=64
        gw,gb,gv=map(torch.empty_like,(w,b,v))
        launch(1,x,w,b,v,grad.contiguous(),gw,gb,gv)
        return grad*gx,gw,gb,gv,grad.sum(1)
def nnap(x,n):return Narrow.apply(x.contiguous(),n['w'],n['b'],n['out'],n['offset'])
if __name__=='__main__':
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(42)
    for sz in (53,64):
        x,w,b,v,off=[torch.randn(shape,device='cuda',requires_grad=True) for shape in [(9,sz,6),(9,6,1,292),(9,6,1,292),(9,6,292,1),(9,6)]]
        a=Narrow.apply(x,w,b,v,off)
        y=torch.relu(x.transpose(1,2).unsqueeze(-1)*w+b)
        target=(y@v).squeeze(-1).transpose(1,2)+off[:,None,:]
        g=torch.randn_like(a)
        fn=lambda q:torch.autograd.grad(q,(x,w,b,v,off),g)
        for t,r in zip([a,*fn(a)],[target,*fn(target)]):
            torch.testing.assert_close(t,r,rtol=1.e-10,atol=1.e-11)
        print('checked NNAP forward, derivatives',sz,flush=True)
