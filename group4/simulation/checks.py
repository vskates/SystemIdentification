"""Training-only numerical checks on the full-state interface and the sequential OBE recursion."""
from study import *
from zheng import lib, RHONN, DT, EPS
from estimation import pem_loss
def test(dest):
    rng=np.random.default_rng(411)
    m=7;d=5
    feat=rng.normal(size=(m,d))
    T=rng.normal(size=(m,6,6))
    b=rng.normal(size=(m,6))
    T[:,0,:]=0.
    z=.2;gain=4.
    c=np.zeros(6);w=np.zeros(6*d);p=4*np.eye(6*d)
    assert lib()(m,d,DT,gain,z,feat,T,b,w,p,c)==0
    wn=0*w;pn=4*np.eye(6*d);cn=0*c
    for i in range(m):
        for j in range(6):
            h=np.kron(T[i,j],feat[i])
            e=b[i,j]-h@wn
            a=h@pn@h
            if min(a,e*e)<=z*z:continue
            u=gain*z*z/(1+a)
            v=pn@h
            wn+=DT*u/(z*z)*e*v
            pn-=DT*u*np.outer(v,v)/((1-u)*z*z+u*a)
            cn[j]+=1
    assert (c==cn).all() and c[0]==0 and 0<c.sum()<m*5
    np.testing.assert_allclose(p,pn,atol=1e-12)
    np.testing.assert_allclose(w,wn,atol=1e-12)
    y,U=data(dest,'train')
    layer=RHONN(y,U,43)
    net=make('4.4',y,U,43)
    with torch.no_grad():
        net.core[2].weight.normal_(std=.03)
        scale=torch.full((12,),.3)
        xx=y[:8,:10].clone()
        uu=U[:8,:9]
        xa,pa,ad=pem_loss(net,xx,uu,scale,check=True,H=I,init=identity)
        xx[:,-1]+=7
        xb,pb,_=pem_loss(net,xx,uu,scale,check=True,H=I,init=identity)
        assert torch.equal(xa,xb) and torch.equal(pa,pb)
        x=y[:10,0];u=U[:10,0]
        torch.testing.assert_close(net.linearize(x,u)[1],torch.func.vmap(torch.func.jacrev(net))(x,u))
        h=layer.basis(x,u)
        torch.testing.assert_close(h+layer.basis(x,-u),2*layer.basis(x,0*u))
        ref,j=transition(x,u,x[:,:6]*0,2)
        r=torch.randn(10,6)
        dv=(transition(x,u,1.e-6*r)[0]-transition(x,u,-1.e-6*r)[0])/2.e-6
        err=float(torch.linalg.vector_norm(dv-(j[...,12:]@r[...,None]).squeeze(-1))/torch.linalg.vector_norm(dv))
        assert err<1.e-5
    info=dict(obe_weights_max_abs=float(np.max(abs(w-wn))),obe_cov_max_abs=float(np.max(abs(p-pn))),
              gates_closed_rows=int(6*m-c.sum()),pem_adjoint_abs=ad,pem_terminal_excluded=True,
              force_jac_rel=err,channels=y.shape[-1],steps=U.shape[1],train_windows=len(y),epsilon=EPS)
    print(info);write(dest/'checks.json',info)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest',type=Path)
    test(ap.parse_args().dest)
