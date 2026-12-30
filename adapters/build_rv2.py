"""Build-time only. Translate pinned BIRDy symbolic MATLAB expressions into C with a VJP."""
from pathlib import Path
import math, re, hashlib, casadi as ca

def symbolic(name, digest, args):
    raw=(Path('models/rv2sq/birdy')/(name+'_RV2SQ.m')).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError('Unrecognized symbolic source: '+name)
    env=dict(pi=math.pi, sin=ca.sin, cos=ca.cos, tanh=ca.tanh, args=args)
    def expr(t):
        t=re.sub(r'in(\d)\((\d+)(?:,:)?\)',lambda m:f'args[{int(m[1])-1}][{int(m[2])-1}]',t)
        return eval(t.replace('.*','*').replace('./','/').replace('.^','**'),{'__builtins__':{}},env)
    for line in raw.decode().splitlines():
        if not line or line.startswith(('function','%')):continue
        var, rhs=line.strip().rstrip(';').split(' = ',1)
        if var in ('M','h'):
            items=rhs.split('[',1)[1].split(']')[0]
            vals=[expr(item) for item in re.split('[,;]',items)]
            return ca.reshape(ca.vertcat(*vals),6,-1)
        env[var]=expr(rhs)

def generate():
    x=ca.SX.sym('x',12); u=ca.SX.sym('u',6); p=ca.SX.sym('p',52)
    geom=[0.]*9+[.27,0.,.07,0.,0.,.23,-.05]
    M=symbolic('Inertia_M_Beta','5d0558d36570b9b0e45b84b4181423dda0e7c3c0ab68618be9425c5827131ae5',[x[:6],geom,p])
    h=symbolic('CorCen_h_Beta','288dc1742e9c1d71cb69950b49c61a59a2c9458f3d356ce9df874ff636987601',[x[:6],x[6:],geom,[0.,0.,9.81],p])
    # Explicit triangular solves avoid pivot choices in the derivative.
    R=ca.chol(M)
    y=u-h
    for i in range(6):
        y[i]=(y[i]-sum(R[j,i]*y[j] for j in range(i)))/R[i,i]
    for i in range(5,-1,-1):
        y[i]=(y[i]-sum(R[i,j]*y[j] for j in range(i+1,6)))/R[i,i]
    adj=ca.SX.sym('adj',6)
    vjp=ca.gradient(ca.dot(y,adj),ca.vertcat(x,u,p))
    gen=ca.CodeGenerator('rv2_eval.c')
    for f in [ca.Function('accel',[x,u,p],[y]),ca.Function('backward_vjp',[x,u,p,adj],[ca.densify(vjp)]),
              ca.Function('mass_mul',[x,u,p],[M@u])]:
        gen.add(f)
    gen.generate()
    Path('rv2_eval.c').replace('models/rv2sq/rv2_eval.c')
if __name__=='__main__':generate()
