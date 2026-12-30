"""Load-dependent extension of MERIt 3.1. Test-time inputs are unchanged."""
import ctypes as C
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import numpy as np
from adapters.merit import Problem, F64, ROOT, NAMES

DIR = ROOT / 'models/tudor'
ORDER = NAMES + ['J2_eff','b2_eff','alpha2','delta2','width2',
                 'J3_eff','b3_eff','alpha3','delta3','width3','c2','c3']
# All coefficients are expressed in the current-derived torque convention.
# For a link reaction L, u = J*a + b*v + c*L + sign(v)*(Fc+alpha*abs(L)+delta*exp(-(v/w)^2)).
# Divide the equation by c for the solver, whose reaction coefficient is one.
def solver_units(p):
    p=np.asarray(p,dtype=float)
    if (p.shape!=(18,) or not np.isfinite(p).all() or np.any(p<0)
            or np.any(p[[0,6,10,11,15,16,17]]<=0) or (p[[8,13]]>=p[16:]).any()):
        raise ValueError('Invalid drive or beam parameters')
    x=p[:16].copy()
    for j in range(2):
        x[2+2*j:4+2*j]/=p[16+j]
        x[6+5*j:10+5*j]/=p[16+j]
    return x

@lru_cache(maxsize=1)
def library():
    key=hashlib.sha256((DIR/'beam.cpp').read_bytes()+(DIR/'loaded.cpp').read_bytes()
                       +os.uname().machine.encode()).hexdigest()[:16]
    dest=ROOT/'.deps'/f'loaded-{key}.so'
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run([os.environ.get('CXX','g++'),'-std=c++17','-O3','-march=native',
                        '-fPIC','-shared',str(DIR/'loaded.cpp'),'-o',str(tmp)],check=True)
        tmp.replace(dest)
    lib=C.CDLL(str(dest))
    lib.loaded.argtypes=[C.c_int]*3+[C.c_double]*2+[F64]*4
    lib.loaded.restype=C.c_int
    lib.static_link.argtypes=[C.c_int,C.c_double]+[F64]*4
    lib.static_link.restype=C.c_int
    lib.elast.argtypes=[C.c_double]+[F64]*5
    lib.elast.restype=C.c_int
    return lib

def point_params(e):
    return np.ascontiguousarray([*e,0.,0.,0.,0.],dtype=float)

def static(q,e,load):
    shape=q.shape
    phi=np.ascontiguousarray(q,dtype=float).reshape(-1,2)
    s=np.empty((len(phi),4)); g=np.empty((len(phi),2))
    if library().static_link(len(phi),load,phi,point_params(e),g,s):
        raise FloatingPointError('No static equilibrium')
    return g.reshape(shape),s.reshape((*shape[:-1],4))

def poles(q,e,load):
    M,K,D=[np.empty((4,4)) for i in range(3)]
    if library().elast(load,np.ascontiguousarray(q,dtype=float),point_params(e),M,K,D):
        raise FloatingPointError('No equilibrium at ring-down pose')
    matrix=np.block([[np.zeros((4,4)),np.eye(4)],[-np.linalg.solve(M,K),-np.linalg.solve(M,D)]])
    roots=np.linalg.eigvals(matrix)
    first=min((z for z in roots if z.imag>1e-6),key=abs)
    return np.array([-first.real,first.imag/(2*np.pi)])

class Loaded(Problem):
    def __init__(self,data,split,cal,horizon=100,substeps=2):
        super().__init__(data,split,horizon,substeps)
        self.initial=np.zeros((len(self.init),12))
        self.initial[:,:4]=self.init
        self.gain=np.array(cal['gain_per_EI'])
        self.lib=library()

    def predict(self,p):
        x=solver_units(p)
        out=np.empty_like(self.y)
        torque=self.torque/np.asarray(p)[16:]
        if self.lib.loaded(len(out),self.h,self.substeps,self.dt,self.payload,x,
                           self.initial,torque,out):
            raise FloatingPointError('Beam solver failed')
        # Gauges calibrated in units of bending moment. Do not fit on forecast data.
        out[:,:,4:]*=self.gain*x[0]
        return out
