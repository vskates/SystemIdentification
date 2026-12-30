"""Zheng et al., IEEE TNNLS 2017, DOI 10.1109/TNNLS.2015.2508738.
TUDOR extension: known mechanical drift + local channel sensitivities.
The paper's OBE law operates on the six scaled velocity innovations.
"""
from mechanics import *
import itertools
DT=.01
EPS=.04884

def lib():
    f=Path(__file__).with_name('obe.cpp')
    out=ROOT/'.deps'/('obe-'+hashlib.sha256(f.read_bytes()+os.uname().nodename.encode()).hexdigest()[:16]+'.so')
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            t=Path(tmp)/'lib.so'
            subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared','-fopenmp-simd',str(f),'-o',str(t)],check=True)
            t.replace(out)
    update=C.CDLL(str(out)).update_observations
    update.argtypes=[C.c_int,C.c_int,C.c_double,C.c_double,C.c_double]+[F64]*6
    update.restype=C.c_int
    return update

class RHONN(torch.nn.Module):
    """Fixed sigmoid products, control-affine readout. 6 x 71 adaptive weights."""
    def __init__(self,x,u,seed):
        super().__init__()
        self.register_buffer('mean',x.mean((0,1)))
        self.register_buffer('std',x.std((0,1)).clamp_min(1.e-6))
        self.register_buffer('u_scale',u.square().mean((0,1)).sqrt().clamp_min(1.e-6))
        pairs=np.array(list(itertools.combinations(range(12),2)))
        self.register_buffer('pairs',torch.tensor(pairs[np.random.default_rng(seed).permutation(len(pairs))[:20]]))
        self.W=torch.nn.Parameter(torch.zeros(6,71),requires_grad=False)
    def basis(self,x,u):
        # tanh(t) = 2 sigmoid(2t) - 1
        a=torch.tanh((x-self.mean)/self.std)
        b=torch.cat([torch.ones_like(a[...,:1]),a],-1)
        pair=a[...,self.pairs[:,0]]*a[...,self.pairs[:,1]]
        ctrl=((u/self.u_scale)[...,None]*b[...,None,:]).flatten(-2)
        return torch.cat([b,a*a,pair,ctrl],-1)/(71**.5)
    def forward(self,x,u):
        return self.basis(x,u)@self.W.T

@torch.no_grad()
def fit(net,y,u,checkpoint,args):
    x=y[:,:-1]
    pred,J=transition(x,u,x[...,:6]*0,2)
    D=torch.tensor([EPS]*4+[1.,1.])/DT
    # Increments and Jacobians in dimensionless state coordinates, not in newtons.
    b=(y[:,1:,6:]-pred[...,6:])*D
    G=J[...,6:,12:]*D[:,None]
    features=net.basis(x,u)
    K=net.W.numel()
    Pmat=4.*np.eye(K)
    cnt=np.zeros(6)
    X,A,Y=map(np64,(features,G,b))
    n=int(np.prod(X.shape[:-1]))
    rc=lib()(n,X.shape[-1],DT,args.lr,args.weight,X,A,Y,net.W.numpy(),Pmat,cnt)
    if rc!=0:raise ValueError('OBE error '+str(rc))
    assert np.isfinite(Pmat).all() and (cnt>0).all()
    np.testing.assert_allclose(Pmat,Pmat.T,atol=2.e-10,rtol=1.e-9)
    eig=np.linalg.eigvalsh(Pmat)
    assert eig.min()>0 and eig.max()<=4.+1.e-8
    loss=float((b-(G@net(x,u)[...,None]).squeeze(-1)).square().mean())
    checkpoint('OBE',1,loss)
    return dict(transitions=n,counts=cnt.astype(int).tolist(),lambda_obe=args.lr,zeta=args.weight,
                epsilon=EPS,dt=DT,P0=4.,eig_min=float(eig.min()),eig_max=float(eig.max()))
