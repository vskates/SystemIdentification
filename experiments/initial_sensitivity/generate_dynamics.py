"""Specialize the same rigid-body MJCF with CRBA/RNEA and an analytic RK1 vector-Jacobian product.
No learned or approximated dynamics. All rigid nominal constants come from RV2SQ MJCF.
"""
from pathlib import Path
import numpy as np,casadi as c, re
from scipy.spatial.transform import Rotation
from xml.etree import ElementTree as ET
root=ET.parse('../../models/rv2sq/rv2sq.xml')
def arr(elem,field):return np.fromstring(elem.get(field),sep=' ')
def rot(elem):
    q=arr(elem,'quat');r=Rotation.from_quat(np.roll(q,-1)).as_matrix()
    r[abs(r)<1e-14]=0
    return c.DM(r)
def numeric(name):return arr(root.find(".//numeric[@name='%s']"%name),'data')
def skew(a):return c.skew(c.reshape(a,3,1))
def mat(A,B,C,D):return c.vertcat(c.horzcat(A,B),c.horzcat(C,D))
zero=c.DM.zeros(3,3)
z=c.SX.sym('z',18);q=z[:6];v=z[6:12];w=z[12:];force=c.SX.sym('f',6)
P=c.SX.sym('P',12);u=c.SX.sym('u',12)
I=[];X=[];F=[];arm=[];fv=[];fc=[];ql=[];tl=[]
vl=np.array([arr(j,'ctrlrange') for j in root.findall('.//actuator/velocity')])
vel=c.DM.zeros(6);acc=c.DM([0,0,0,0,0,9.81]);axis=c.DM([0,0,1,0,0,0])
for i,body in enumerate(root.findall('.//body')):
    C=c.cos(q[i]);S=c.sin(q[i])
    A=c.vertcat(c.horzcat(C,S,0),c.horzcat(-S,C,0),c.horzcat(0,0,1))@rot(body).T
    X.append(mat(A,zero,-A@skew(arr(body,'pos')),A))
    inert=body.find('inertial');j=body.find('joint')
    m=float(inert.get('mass'));r=skew(arr(inert,'pos'))
    Ic=rot(inert)@c.diag(c.DM(arr(inert,'diaginertia')))@rot(inert).T
    Ic=np.array(Ic);Ic[abs(Ic)<1e-15]=0
    I.append(mat(c.DM(Ic)-m*r@r,m*r,-m*r,m*c.DM.eye(3)))
    arm.append(float(j.get('armature')));fv.append(float(j.get('damping')));fc.append(float(j.get('frictionloss')))
    ql.append(arr(j,'range'));tl.append(arr(j,'actuatorfrcrange'))
    vel=X[i]@vel+axis*v[i]
    crm=mat(skew(vel[:3]),zero,skew(vel[3:]),skew(vel[:3]))
    acc=X[i]@acc+crm@axis*v[i]
    F.append(I[i]@acc-crm.T@I[i]@vel)
M=c.SX.zeros(6,6);h=c.SX.zeros(6)
for i in reversed(range(6)):
    h[i]=F[i][2]
    col=I[i][:,2];M[i,i]=col[2]+arm[i]
    for j in range(i-1,-1,-1):
        col=X[j+1].T@col
        M[j,i]=M[i,j]=col[2]
    if i:
        I[i-1]=I[i-1]+X[i].T@I[i]@X[i]
        F[i-1]=F[i-1]+X[i].T@F[i]
L=c.SX.eye(6);D=c.SX.zeros(6);rhs=force-h
for i in reversed(range(6)):
    D[i]=1/M[i,i]
    for j in range(i):
        L[i,j]=M[i,j]*D[i]
        rhs[j]-=L[i,j]*rhs[i]
        for k in range(j+1):M[j,k]-=L[i,j]*M[i,k]
a=c.SX.zeros(6)
for i in range(6):
    a[i]=D[i]*rhs[i]
    for j in range(i):a[i]-=L[i,j]*a[j]
def clip(s,l):
    l=np.array(l)
    return c.fmin(c.fmax(s,l[:,0]),l[:,1])
exert=clip(numeric('Ktau')*(P[:6]*(clip(u[:6],ql)-q)+P[6:]*(clip(u[6:],vl)-w)),tl)-c.DM(fv)*v-c.DM(fc)*c.tanh(100*v)
ar=c.substitute(a,force,exert)
dt=.0002
y=clip(q+dt*v,ql)
nextz=c.vertcat(y,clip(v+dt*c.fmin(c.fmax(ar,-500),500),vl),(y-q)/dt)
b=c.SX.sym('bar',18)
grad=c.jtimes(nextz,c.vertcat(z,P),b,True)
def make(name,inputs,out):
    fn=c.Function(name,inputs,[out],{'cse':True})
    print(name,fn.n_nodes(),fn.sz_w()); fn.generate(name+'.c')
    s=Path(name+'.c').read_text().split('static int casadi_f0(')[1].split('return 0;')[0].split('{',1)[1]
    s=s.replace('casadi_real','double').replace('casadi_sq','sq').replace('casadi_fmin','fmin').replace('casadi_fmax','fmax')
    s=re.sub(r'arg\[(\d+)\]\? arg\[(\d+)\]\[(\d+)\] : 0',r'i\1[\3]',s)
    s=s.replace('if (res[0]!=0) res[0]','out')
    assert all(k not in s for k in ['arg[','res[','casadi_']),[l for l in s.splitlines() if 'arg[' in l or 'casadi_' in l][:3]
    return 'FUNC '+name+'('+','.join('const double *i%d'%i for i in range(len(inputs)))+',double *out){\n'+s+'}\n'
Path('rv_steps.h').write_text(make('advance',[z,P,u],nextz)+make('adjoint',[z,P,u,b],grad)+make('accel',[q,v,force],a))
