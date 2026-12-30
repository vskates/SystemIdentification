"""GRS on overlapping training windows and PEM with a past-only moving horizon.
Use normalized states throughout. Solver from Scalable-PEM-MHE, see vendor/pem.
"""
from mechanics import *
from vendor.pem.core import solve_block_tridiagonal_batch

def mv(a,x):
    return (a@x.unsqueeze(-1)).squeeze(-1)
def block_solve(diag,upper,rhs):
    sol=solve_block_tridiagonal_batch(list(diag.unbind(1)),list(upper.unbind(1)),
             list(upper.transpose(-1,-2).unbind(1)),list(rhs.unbind(1)))
    return sol.reshape_as(rhs)

@torch.no_grad()
def grs_window(y,u,scale,H=H,init=init):
    """Gauss-Newton on constrained trajectory with time-indexed forces."""
    nb,n,_=u.shape
    x0=init(y[:,0])
    x=rollout(x0,u,mode=0)
    r=torch.zeros(nb,n,6)
    C=H/scale[:,None]
    # Weak initial prior, sensor errors at every point. Diagonal R and R_delta.
    prior=torch.tensor([.10]*4+[1.,1.]+[.15]*4+[1.,1.])
    L=.12; D=.45
    for it in range(3):
        F,G=transition(x[:,:-1],u,r,1)
        # Ordering per stage is (x_i,r_i,lambda_i), with last block x_n.
        diag=torch.zeros(nb,n,30,30)
        diag[:,:,:12,:12]=C.T@C+1.e-7*torch.eye(12)
        diag[:,0,:12,:12]+=prior.diag()
        diag[:,:,12:18,12:18]=(L+2*D)*torch.eye(6)
        diag[:,[0,-1],12:18,12:18]-=D*torch.eye(6)
        # Sticking can set an entire velocity row to zero. A small process
        # covariance keeps the stage pivot invertible in this active set.
        diag[:,:,18:,18:]=-1e-7*torch.eye(12)
        diag[:,:,18:,:18]=-G
        diag[:,:,:18,18:]=-G.transpose(-1,-2)
        U=torch.zeros(nb,n-1,30,30)
        U[:,:,18:,:12]=torch.eye(12)
        U[:,:,12:18,12:18]=-D*torch.eye(6)
        end=torch.zeros(nb,30,12)
        end[:,18:]=torch.eye(12)
        g=((y-x@H.T)/scale)@C
        g[:,0]+=prior*(x0-x[:,0])
        b=torch.zeros(nb,n,30)
        b[:,:,:12]=g[:,:-1]
        b[:,:,12:18]=-L*r
        b[:,:-1,12:18]+=D*torch.diff(r,dim=1)
        b[:,1:,12:18]-=D*torch.diff(r,dim=1)
        b[:,:,18:]=F-x[:,1:]
        blocks=list(diag.unbind(1))+[(C.T@C+1.e-7*torch.eye(12)).expand(nb,12,12)]
        upper=list(U.unbind(1))+[end]
        lower=[z.transpose(-1,-2) for z in upper]
        rhs=list(b.unbind(1))+[g[:,-1]]
        sol=solve_block_tridiagonal_batch(blocks,upper,lower,rhs)
        a=sol[:,:-12].reshape(nb,n,30)
        dx=torch.cat([a[:,:,:12],sol[:,None,-12:]],dim=1)
        # Trust-region damping of each simultaneous update.
        step=torch.clamp(1.5/a[:,:,12:18].abs().amax(dim=(1,2),keepdim=True).clamp_min(1e-8),max=.8)
        x+=step*dx
        r+=step*a[:,:,12:18]
    assert torch.isfinite(r).all()
    return x,r

def guided(net,y,u,nom,scale,checkpoint,args,H=H,init=init):
    # 25-sample overlapping estimation windows. No window crosses a 100-point reset.
    pieces=[];controls=[];targets=[];first=None
    for i in range(0,76,15):
        a=[]
        for idx in torch.arange(len(y)).split(48):
            a.append(grs_window(y[idx,i:i+25],u[idx,i:i+24],scale,H,init))
        xx=torch.cat([v[0] for v in a]);rr=torch.cat([v[1] for v in a])
        if i==0:first=xx[:,0].clone()
        pieces.append(xx[:,:-1].reshape(-1,12))
        controls.append(u[:,i:i+24].reshape(-1,2))
        targets.append(rr.reshape(-1,6))
    states,ctrl,tar=map(torch.cat,(pieces,controls,targets))
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr)
    print('GRS observations, target rms',len(tar),tar.square().mean().sqrt().item())
    for ep in range(1,13):
        for idx in torch.randperm(len(tar)).split(2048):
            opt.zero_grad()
            loss=(net(states[idx],ctrl[idx])-tar[idx]).square().mean()
            loss.backward()
            opt.step()
        if ep in [1,4,8,12]:checkpoint('supervised',ep,float(loss.detach()))
    return first

@torch.no_grad()
def mhe_blocks(net,x,u,y,ref,scale,weight,H=H):
    """Inner objective with process errors eliminated using w = x_next - F."""
    r,dr=net.linearize(x,u)
    f,G=transition(x,u,r,1)
    A=G[...,:12]+G[...,12:]@dr
    B=G[...,12:]
    # Relative variances in normalized coordinates. Retain the last output solely for PEM.
    arrival=torch.tensor([.3]*4+[.04]*2+[.7]*4+[.08]*2).pow(-2)
    Q=weight*torch.tensor([.010]*4+[.007]*2+[.08]*4+[.055]*2).pow(-2)
    obs=scale*.25
    C=H/obs[:,None]
    diag=(C.T@C).expand(len(x),x.shape[1],12,12).clone()
    diag[:,0]=arrival.diag()
    rhs=((y[:,:-1]-x@H.T)/obs)@C
    rhs[:,0]=arrival*(ref-x[:,0])
    AtQ=A[:,:-1].transpose(-1,-2)*Q
    diag[:,:-1]+=AtQ@A[:,:-1]
    diag[:,1:]+=Q.diag()
    gap=x[:,1:]-f[:,:-1]
    rhs[:,:-1]+=mv(AtQ,gap)
    rhs[:,1:]-=gap*Q
    return diag,-AtQ,rhs,A,B,f,Q

def pem_loss(net,y,u,scale,weight=1.,check=False,H=H,init=init):
    """One-step prediction at the end of each estimation window.
    GN implicit hypergradient with the local transition Jacobians held fixed.
    """
    with torch.no_grad():
        ref=init(y[:,0])
        x=rollout(ref,u[:,:-1],net,mode=0)
        for it in range(3):
            diag,upper,b,*_=mhe_blocks(net,x,u,y,ref,scale,weight,H)
            update=block_solve(diag,upper,b)
            x+=.8*update
        diag,upper,b,A,B,f,Q=mhe_blocks(net,x,u,y,ref,scale,weight,H)
        e=(f[:,-1]@H.T-y[:,-1])/scale
        value=e.square().sum(-1).mean()/3
        gy=2*(e/scale)@H/(len(y)*3)
        rhs=torch.zeros_like(x)
        rhs[:,-1]=mv(A[:,-1].transpose(-1,-2),gy)
        lam=block_solve(diag,upper,rhs)
        dF=torch.empty_like(x)
        dF[:,-1]=gy
        dF[:,:-1]=Q*(lam[:,1:]-mv(A[:,:-1],lam[:,:-1]))
        dR=mv(B.transpose(-1,-2),dF)
        if check:
            # Tangent versus adjoint, independent forward solve.
            dr=torch.randn_like(dR)
            df=mv(B,dr)
            tangent_rhs=torch.zeros_like(x)
            tangent_rhs[:,1:]=df[:,:-1]*Q
            tangent_rhs[:,:-1]+=mv(upper,df[:,:-1])
            dx=block_solve(diag,upper,tangent_rhs)
            direct=(gy*(df[:,-1]+mv(A[:,-1],dx[:,-1]))).sum()
            torch.testing.assert_close(direct,(dr*dR).sum(),atol=1.e-9,rtol=1.e-8)
            return x,f[:,-1],float(abs(direct-(dr*dR).sum()))
    work=(dR*net(x,u)).sum()
    return value+(work-work.detach())

def pem_fit(net,y,u,scale,checkpoint,args,H=H,init=init):
    # Adjacent estimation windows cover the 99 transitions.
    n=args.pem_horizon
    ix=torch.arange(99//n)[:,None]*n+torch.arange(n+1)
    Y=y[:,ix].reshape(-1,n+1,y.shape[-1])
    U=u[:,ix[:,:-1]].reshape(-1,n,2)
    opt=torch.optim.Adam(net.parameters(),lr=args.lr)
    for ep in range(1,args.epochs+1):
        losses=[]
        for idx in torch.randperm(len(Y)).split(args.batch*3 if n==9 else args.batch):
            opt.zero_grad()
            loss=pem_loss(net,Y[idx],U[idx],scale,args.weight,H=H,init=init)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step();losses.append(float(loss.detach()))
        checkpoint('PEM',ep,float(np.mean(losses)))
