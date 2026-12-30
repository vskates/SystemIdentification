import os
"""Batch the same sysidmjx rollout and different independent Adam states using vmap."""
from pathlib import Path
import numpy as np, time, sys
import jax, jax.numpy as jnp, optax
from adapters import trajid
from data.birdy_inputs import inputs
import inspect
root=Path(__file__).resolve().parent
out=Path(os.environ.get('SPAN_WORK','runs/initial_sensitivity'))
z=np.load(root/'starts.npz')
data=np.load('data/rv2sq_standard.npz')
q,v=data['q'],data['dq']
# Stop the original adapter just before its file-oriented scalar fit loop.
def callbacks():
    code=inspect.getsource(trajid.fit).split('    cfg=SimpleNamespace')[0]
    ns=vars(trajid).copy()
    exec(code+'    return loader,lambda t,b:loss(t,*args(b)),initial\n',ns)
    return ns['fit'](inputs('trajid',0),inputs('trajid',1),out,100,42,pd_only=True,horizon=12,lr=.01)
loader,loss,base=callbacks()
assert np.allclose(.8*z['g'],base)
indexes=jnp.linspace(0,len(loader.val.indices)-1,64,dtype=int)
key=jax.random.PRNGKey(42)
schedule=[]
for _ in range(100):
    key,sub=jax.random.split(key)
    schedule.append(np.asarray(loader.sample_train_batch(sub,64)['time_index'][:,0]))
schedule=jnp.array(np.stack(schedule))
np.savez(out/'schedule.npz',train=np.asarray(schedule),val=np.asarray(indexes))
Q=jnp.array(q); V=jnp.array(v); U=jnp.asarray(np.c_[data['q_ref'],data['dq_ref']][data['sample_idx']])
def batch(j,ii):
    ii=ii[:,None]+jnp.arange(12)[None,:]
    return dict(qpos_hist=Q[j,ii[:,:1]],qvel_hist=V[j,ii[:,:1]],qact_hist=U[ii[:,:1]],qact_ctrl=U[ii],control={},qpos_next=Q[j,ii+1],qvel_next=V[j,ii+1],time_index=ii.astype(jnp.int32))
def criterion(w,j,ii):
    return loss({'relative_log':w},batch(j,ii))
tx=optax.adam(.01)
def one(w,state,j,ii):
    value,grad=jax.value_and_grad(criterion)(w,j,ii)
    upd,st=tx.update(grad,state,w)
    par=optax.apply_updates(w,upd)
    return par,st,criterion(par,(j+1)%52,indexes),value
step=jax.jit(jax.vmap(one,(0,0,0,None)),donate_argnums=(0,1))
def run(ids,epochs):
    w=jnp.asarray(np.log(z['g0'][ids%25]/base))
    state=jax.vmap(tx.init)(w)
    j=jnp.asarray(ids//25)
    hist=[];start=time.time()
    for ep in range(epochs):
        w,state,e,y=step(w,state,j,schedule[ep])
        v=np.asarray(e);hist.append(np.c_[v,np.asarray(y),np.asarray(w)])
        if ep in [0,1,4,9,24,49,74,99]:
            print('traj',int(ids[0]),ep,'elapsed',round(time.time()-start,3),'val',v.mean(),flush=True)
    hist=np.stack(hist)
    assert np.isfinite(hist).all()
    ix=hist[:,:,0].argmin(0)
    return dict(ids=ids,est=base*np.exp(hist[ix,np.arange(len(ids)),2:]),best=ix+1,history=hist[:,:,:2])
if __name__=='__main__':
    size=int(sys.argv[1])
    epochs=int(sys.argv[2])
    for start in range(0,int(os.environ.get("SPAN_STOP","1300")),size):
        f=out/f'traj_{start:04d}_{size}.npz'
        if f.exists(): continue
        r=run(np.arange(start,min(start+size,1300)),epochs)
        if epochs<100:break
        np.savez(f,**r)
