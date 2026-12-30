"""Accelerate repeated calls to the standard MuJoCo replay. Use one process per model."""
import ctypes as C
from pathlib import Path
import subprocess
import numpy as np
import mujoco as mj
from adapters.common import XML

LIB=Path('.deps/fast.so')
SOURCE=Path(__file__).with_suffix('.c')

def build():
    if LIB.exists() and LIB.stat().st_mtime_ns>=SOURCE.stat().st_mtime_ns:
        return
    root=Path(mj.__file__).parent
    lib=next(root.glob('libmujoco.so.*'))
    LIB.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['cc','-shared','-fPIC','-O3',str(SOURCE),'-I'+str(root/'include'),
                    str(lib),'-lm','-Wl,-rpath,'+str(root),'-o',str(LIB)],check=True)

def _init():
    m=mj.MjModel.from_xml_path(str(XML))
    assert m.nq==m.nv==6 and m.nu==12
    kt=m.numeric('Ktau').data.copy()
    k=m.numeric('friction_slope').data[0]
    fv,fc=m.dof_damping.copy(),m.dof_frictionloss.copy()
    m.dof_frictionloss[:]=0
    m.dof_damping[:]=0
    m.jnt_limited[:]=False
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_ACTUATION)|int(mj.mjtDisableBit.mjDSBL_CONSTRAINT)
    m.opt.integrator=mj.mjtIntegrator.mjINT_RK4
    d=mj.MjData(m)
    run=C.CDLL(str(LIB)).run
    arr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    run.argtypes=[C.c_void_p]*2+[C.c_int]+[arr]*6+[C.c_double,arr]
    run.restype=None
    return m,d,kt,k,fv,fc,run

_ctx=None
def fast(record,p):
    global _ctx
    if _ctx is None: _ctx=_init()
    m,d,kt,k,fv,fc,run=_ctx
    q,v=record['q_ref'],record['dq_ref']
    p=np.ascontiguousarray(p,dtype=float)
    if q.shape!=v.shape or q.ndim!=2 or q.shape[1]!=6 or len(q)<2 or p.shape!=(12,):
        raise ValueError('Expected paired RV2SQ commands with six axes and twelve gains')
    if not np.isclose(record['t_ctrl'][1]-record['t_ctrl'][0],m.opt.timestep,atol=1.e-14,rtol=1.e-10):
        raise ValueError('Unexpected command period')
    out=np.empty_like(q,order='C')
    run(m._address,d._address,len(q),np.ascontiguousarray(q),np.ascontiguousarray(v),p,kt,fv,fc,k,out)
    if any(w.number for w in d.warning) or not np.isfinite(out).all():
        raise RuntimeError('MuJoCo replay failed')
    return out[record['sample_idx']]
