"""Fixed TUDOR simulator experiment. No external force labels in the fit files."""
from mechanics import *
import argparse
from pathlib import Path

def truth(x):
    # Scaled force coordinates. Bending comes first, then joint torques.
    si=x*torch.tensor(SX)
    eta, q, deta, dq=si.split([4,2,4,2],-1)
    bend=-.32*torch.tanh(eta/torch.tensor([.01,.03,.01,.03]))-.12*torch.tanh(deta/torch.tensor([.10,.10,.20,.60]))
    joint=-.32*torch.tanh(dq/.18)+.12*torch.sin(2*q)
    return torch.cat((bend,joint),dim=-1)

@torch.no_grad()
def generate(dest):
    dest.mkdir(parents=True,exist_ok=True)
    spec=dict(p=P.tolist(),SX=SX.tolist(),SR=SR.tolist(),H=H.tolist(),epsilon=.04884,dt=.01,
              source_sha256=DATA_HASH,splits={},noise_fraction=.005,noise_seed=431013)
    rng=np.random.default_rng(spec['noise_seed'])
    for name in ('train','validation','test'):
        ids,_,u,x0=split(name)
        x=[x0];r=[]
        for i in range(99):
            r.append(truth(x[-1]))
            nx,_=transition(x[-1],u[:,i],r[-1])
            x.append(nx)
        X=torch.stack(x,1)
        R=torch.stack(r,1)
        if name=='train':
            sigma=spec['noise_fraction']*X.std((0,1),unbiased=False).numpy()
            spec['sigma_scaled']=sigma.tolist()
        noisy=X.numpy()+sigma*rng.normal(size=X.shape)
        path=dest/(name+'.npz')
        np.savez_compressed(path,rep_id=ids,x=noisy,u=u.numpy()[:,:99])
        spec['splits'][name]=dict(ids=ids,windows=len(X),sha=hashlib.sha256(path.read_bytes()).hexdigest())
        if name=='test':
            np.savez_compressed(dest/'reference.npz',x=X.numpy(),r=R.numpy(),rep_id=ids)
            spec['reference_sha']=hashlib.sha256((dest/'reference.npz').read_bytes()).hexdigest()
        assert torch.isfinite(X).all()
        print(name,ids,tuple(X.shape),flush=True)
        if name=='train':
            print('training std (SI)',sigma*SX/spec['noise_fraction'])
            print('training forces rms (SI)',R.square().mean((0,1)).sqrt().numpy()*SR)
    (dest/'protocol.json').write_text(json.dumps(spec,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest',type=Path)
    generate(ap.parse_args().dest)
