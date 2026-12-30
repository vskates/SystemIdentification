"""Small independent checks on training data before test. Run with the MERIt4 interpreter."""
from train import *
from estimation import pem_loss
from adapters.merit_load import Loaded

def check():
    torch.manual_seed(101)
    data=split('train')
    _,y,u,x=data
    nom=rollout(x,u[:,:-1],mode=0)
    scale=groupweights(metrics(nom@H.T,y))
    direct=Loaded(DEFAULT,'train',CAL).predict(P)
    orig=float(np.max(np.abs(direct-(nom@H.T).numpy())))
    assert orig<1e-8
    net=Network(y,u)
    with torch.no_grad():
        net.core[2].weight.normal_(std=.03)
        sample=nom[:15,7];a=u[:15,7]
        r,dr=net.linearize(sample,a)
        v=torch.randn_like(sample);h=1e-6
        e=(net(sample+h*v,a)-net(sample-h*v,a))/(2*h)
        err=float((e-(dr@v.unsqueeze(-1)).squeeze(-1)).abs().max())
        assert err<1e-7
        f,G=transition(sample,a,r,3)
        w=torch.randn_like(r)
        diff=(transition(sample+h*v,a,r+h*w)[0]-transition(sample-h*v,a,r-h*w)[0])/(2*h)
        pred=(G@torch.cat([v,w],-1).unsqueeze(-1)).squeeze(-1)
        rel=float((pred-diff).norm()/diff.norm())
        assert rel<1e-4
        yy=y[:12,:10].clone(); uu=u[:12,:9]
        xa,pa,ad=pem_loss(net,yy,uu,scale,check=True)
        yy[:,-1]+=7
        xb,pb,_=pem_loss(net,yy,uu,scale,check=True)
        torch.testing.assert_close(xa,xb,rtol=0,atol=0)
        torch.testing.assert_close(pa,pb,rtol=0,atol=0)
        pred1=evaluate(net,data)[1]
        changed=y.clone();changed[:,1:]=torch.randn_like(y[:,1:])
        pred2=evaluate(net,(data[0],changed,u,init(changed[:,0])))[1]
        torch.testing.assert_close(pred1,pred2,rtol=0,atol=0)
        out=dict(physics_max_abs=orig,network_derivative_max_abs=err,step_jac_rel=rel,
                 pem_gn_adjoint_abs=ad,terminal_excluded=True,open_loop_no_future_outputs=True,
                 windows=len(x),horizon=len(y[0])-1,observed_channels=y.shape[-1])
    print(json.dumps(out,indent=2))
if __name__=='__main__':check()
