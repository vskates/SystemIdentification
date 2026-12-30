"""Exact 3.1 stepping with two additional generalized-force ports, no refit."""
import ctypes as C
from pathlib import Path
import os, json, hashlib, subprocess, tempfile
import numpy as np
import torch
from adapters.merit import ROOT, DEFAULT, inputs, F64
from adapters.merit_load import solver_units

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get('TUDOR_MODEL', ROOT/'reference/merit'))
P = np.array(json.loads((BASE/'selection.json').read_text())['chosen']['params'])
CAL = json.loads((BASE/'calibration.json').read_text())
SX = np.array([.01,.03,.01,.03,.1,.1,.2,.6,.2,.6,.4,.4])
# First four are tip forces & moments, last two act on link joint balances.
SR = np.array([.55,.085,.35,.055,.40,.16])
DATA_HASH='8be48e7ecbca47f49598569495a2c6abf931512841a2ee4ecabdc33746004b58'
if DEFAULT.exists() and DEFAULT.stat().st_size>1024: assert hashlib.sha256(DEFAULT.read_bytes()).hexdigest()==DATA_HASH
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

def compile_lib():
    src = ROOT/'models/tudor'
    code = (src/'loaded.cpp').read_text().split('extern "C" int loaded(')[0]
    for old,new in [('const Drive *d){','const Drive *d,const double* force){'),
                    ('b[i]*=dt;', 'b[i]=(b[i]+force[i])*dt;')]:
        assert code.count(old)==1
        code=code.replace(old,new)
    code += (HERE/'step.cpp').read_text()
    digest=hashlib.sha256(code.encode()+(src/'beam.cpp').read_bytes()+os.uname().nodename.encode()).hexdigest()[:16]
    dest=ROOT/'.deps'/('group4-'+digest+'.so')
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            f=Path(tmp)/'g4.cpp'
            f.write_text(code)
            subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared','-fopenmp',
                            '-I',str(src),str(f),'-o',str(f.with_suffix('.so'))],check=True)
            f.with_suffix('.so').replace(dest)
    lib=C.CDLL(str(dest))
    lib.batch_step.argtypes=[C.c_int,C.c_int,F64,C.c_double]+[F64]*7
    lib.initialize.argtypes=[C.c_int,F64,C.c_double,F64,F64,F64]
    return lib
LIB=compile_lib()
def np64(x):
    return np.ascontiguousarray(x.detach().numpy() if torch.is_tensor(x) else x,dtype=np.float64)
PS=solver_units(P)
def transition(x,u,r,grad=0,pars=PS):
    shape=tuple(x.shape[:-1])
    assert x.shape[-1]==12 and tuple(u.shape)==shape+(2,) and tuple(r.shape)==shape+(6,)
    out=np.empty(shape+(12,))
    jac=np.zeros(shape+(12,18)) if grad else np.empty(1)
    if LIB.batch_step(out.size//12,grad,pars,.2,SX,SR,np64(x),np64(u),np64(r),out,jac):
        raise FloatingPointError("Unstable mechanical step")
    return torch.from_numpy(out),torch.from_numpy(jac)

class Step(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,u,r,mode):
        out,jac=transition(x,u,r,mode)
        ctx.save_for_backward(jac)
        return out
    @staticmethod
    def backward(ctx,dy):
        g=(dy.unsqueeze(-2)@ctx.saved_tensors[0]).squeeze(-2)
        return g[...,:12],None,g[...,12:],None

def observation():
    H=np.zeros((8,12))
    H[0,4]=H[1,5]=H[2,10]=H[3,11]=1
    for i,(l,pos) in enumerate(((.430,[.046,.260]),(.410,[.045,.235]))):
        r=np.array(pos)/l
        j=slice(i*2,i*2+2)
        H[4+2*i:6+2*i,j]=(-2000/l)*P[0]*np.array(CAL['gain_per_EI'])[j,None]*np.column_stack([(6-12*r)/l,6*r-2])
    return torch.tensor(H*SX[None,:])
H=observation()

def init(y):
    a=np64(y)
    x=np.empty(a.shape[:-1]+(12,))
    assert a.shape[-1]==8
    if LIB.initialize(x.size//12,PS,.2,SX,a,x):raise ValueError('initialization')
    return torch.tensor(x)
def split(s):
    if hashlib.sha256(DEFAULT.read_bytes()).hexdigest()!=DATA_HASH: raise ValueError('Run ./fetch-data merit')
    ids,y,u,dt,load=inputs(DEFAULT,s)
    assert dt==.01 and load==.2
    y=torch.tensor(y.reshape(-1,100,8))
    u=torch.tensor((u/P[16:]).reshape(-1,100,2))
    return ids,y,u,init(y[:,0])
def rollout(x,u,net=None,mode=1):
    states=[x]
    for i in range(u.shape[1]):
        a=u[:,i]
        r=net(x,a) if net is not None else x.new_zeros(len(x),6)
        x=Step.apply(x,a,r,mode) if torch.is_grad_enabled() and mode else transition(x,a,r)[0]
        states.append(x)
    return torch.stack(states,dim=1)

def metrics(obs,y):
    # Match the group-3.1 definitions, incl. the t=0 strain, exclude q,dq at t=0.
    d=obs-y
    rms=lambda a:float(a.square().mean().sqrt())
    def center(a):return a-a.mean(1,keepdim=True)
    spec=lambda a:torch.fft.rfft(center(a),dim=1).abs()
    q,v,s=d[:,1:,:2],d[:,1:,2:4],d[:,:,4:]
    J=rms(d[:,:,:2])/rms(y[:,:,:2])+rms(spec(obs[:,:,4:])-spec(y[:,:,4:]))/rms(spec(y[:,:,4:]))
    return dict(q=rms(q),dq=rms(v),s=rms(s),s_future=rms(s[:,1:]),J=J,ac_pct=100*rms(center(s))/rms(center(y[:,:,4:])))
