"""Equivalent fast evaluator for RV-2SQ base coordinates; use exact BIRDy symbolic regressor to recover a representative spatial inertia."""
from pathlib import Path
import numpy as np,casadi as c, re
from scipy.spatial.transform import Rotation
from xml.etree import ElementTree as ET
root=ET.parse('../../models/rv2sq/rv2sq.xml')
def arr(elem,field):return np.fromstring(elem.get(field),sep=' ')
def rot(elem):
    r=Rotation.from_quat(np.roll(arr(elem,'quat'),-1)).as_matrix()
    return c.DM(np.round(r,14))
def skew(a):return c.skew(c.reshape(a,3,1))
def mat(A,B,C,D):return c.vertcat(c.horzcat(A,B),c.horzcat(C,D))
def mapping(name):
    env={'in1':np.eye(78)}
    for l in Path('../../models/rv2sq/birdy/Regressor_'+name+'_RV2SQ.m').read_text().splitlines()[7:]:
        key,val=l.strip().rstrip(';').split(' = ')
        val=re.sub(r'in1\((\d+),:\)',lambda m:f'in1[{int(m[1])-1}]',val).replace('.*','*').replace('./','/').replace(';',',')
        env[key]=eval(val,{'__builtins__':{}},env)
    return np.array(env[name])
B=mapping('Beta'); dep=mapping('Xhi_d')
A=np.linalg.inv(np.r_[B,dep])[:,:52]
A[np.abs(A)<1e-14]=0
assert np.max(abs(B@A-np.eye(52)))<1.e-12
p=c.SX.sym('p',52); full=c.sparsify(c.DM(A))@p
zero=c.DM.zeros(3,3)
z=c.SX.sym('z',12);q=z[:6];v=z[6:12];u=c.SX.sym('u',6)
I=[];X=[];F=[];arm=[];fv=[];fc=[]
vel=c.DM.zeros(6);acc=c.DM([0,0,0,0,0,9.81]);axis=c.DM([0,0,1,0,0,0])
for i,body in enumerate(root.findall('.//body')):
    C=c.cos(q[i]);S=c.sin(q[i])
    R=c.vertcat(c.horzcat(C,S,0),c.horzcat(-S,C,0),c.horzcat(0,0,1))@rot(body).T
    X.append(mat(R,zero,-R@skew(arr(body,'pos')),R))
    x=full[13*i:13*i+13]
    Ic=c.reshape(x[[0,1,2,1,3,4,2,4,5]],3,3)
    r=skew(x[6:9])
    I.append(mat(Ic,r,-r,x[9]*c.DM.eye(3)))
    arm.append(x[10]);fv.append(x[11]);fc.append(x[12])
    vel=X[i]@vel+axis*v[i]
    crm=mat(skew(vel[:3]),zero,skew(vel[3:]),skew(vel[:3]))
    acc=X[i]@acc+crm@axis*v[i]
    F.append(I[i]@acc-crm.T@I[i]@vel)
M=c.SX.zeros(6,6);h=c.SX.zeros(6)
for i in reversed(range(6)):
    h[i]=F[i][2]+fv[i]*v[i]+fc[i]*c.tanh(100*v[i])
    col=I[i][:,2];M[i,i]=col[2]+arm[i]
    for j in range(i-1,-1,-1):
        col=X[j+1].T@col
        M[j,i]=M[i,j]=col[2]
    if i:
        I[i-1]=I[i-1]+X[i].T@I[i]@X[i]
        F[i-1]=F[i-1]+X[i].T@F[i]
L=c.chol(M)
a=u-h
for i in range(6):a[i]=(a[i]-sum(L[j,i]*a[j] for j in range(i)))/L[i,i]
for i in range(5,-1,-1):a[i]=(a[i]-sum(L[i,j]*a[j] for j in range(i+1,6)))/L[i,i]
b=c.SX.sym('bar',6)
grad=c.densify(c.jtimes(a,c.vertcat(z,u,p),b,True))
def make(name,inputs,out):
    fn=c.Function(name,inputs,[out],{'cse':True})
    print(name,fn.n_nodes(),fn.sz_w()); fn.generate(name+'.c')
    s=Path(name+'.c').read_text().split('static int casadi_f0(')[1].split('return 0;')[0].split('{',1)[1]
    s=s.replace('casadi_real','double').replace('casadi_sq','sq').replace('casadi_fmin','fmin').replace('casadi_fmax','fmax')
    s=re.sub(r'arg\[(\d+)\]\? arg\[(\d+)\]\[(\d+)\] : 0',r'i\1[\3]',s)
    s=s.replace('if (res[0]!=0) res[0]','out')
    assert all(k not in s for k in ['arg[','res[','casadi_'])
    return 'FUNC '+name+'('+','.join('const double *i%d'%i for i in range(len(inputs)))+',double *out){\n'+s+'}\n'
Path('rv.h').write_text(make('fwd',[z,u,p],a)+make('bwd',[z,u,p,b],grad)+make('mass',[z,u,p],M@u))
truth=np.loadtxt('../../models/rv2sq/beta.txt')
rng=np.random.default_rng(20261229)
start=truth*(1+rng.normal(0,.15,(25,52)))
inp=np.load('../../../../rv2sq_standard.npz')
qs=inp['q'][0,1:]
mfun=c.Function('m',[z,p],[M])
for s,x in enumerate(start):
    mv=np.asarray(mfun(np.c_[qs,np.zeros_like(qs)].T,x)).T.reshape(-1,6,6)
    ev=np.linalg.eigvalsh(mv)
    if np.min(ev)<.005:print(s,'small eigenvalue',np.min(ev))
    assert np.min(ev)>0
np.savez('initial.npz',p=truth,p0=start)
