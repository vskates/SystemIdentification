"""Adapter for the author's sysidmjx loss, window sampler, optimizer and model selection."""
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
from sysidmjx.config import TrainConfig, ExperimentConfig, LoggingConfig
from sysidmjx.data.loader import make_windows_from_arrays, DatasetSplit, TrajectoryDataLoader
from sysidmjx.core import generate_loss_train_functions
from sysidmjx.solvers.adam import fit_adam
import rv2sq
from .common import nominal,score

def windows(x, horizon=6):
    records=x if isinstance(x,list) else [x]
    parts=[]
    for i,rec in enumerate(records):
        q,v=rec["q"],rec["dq"]
        u=np.column_stack([rec["q_ref"],rec["dq_ref"]])
        idx=rec["sample_idx"]
        parts.append(make_windows_from_arrays(q,v,u[idx],{},q,v,i,1,horizon,jnp.float64))
    z=jax.tree.map(lambda *arrays:jnp.concatenate(arrays,axis=0),*parts)
    return DatasetSplit(z,jnp.arange(len(z["run_id"])))


def fit(train,val,out,steps,seed,*,pd_only=False,horizon=6,lr=None):
    m,template,p=rv2sq.load()
    loader=TrajectoryDataLoader(windows(train,horizon),windows(val,horizon))
    # All published repeats use the same commands and the same sampling clock.
    if isinstance(train,list):
        for rec in train[1:] + val:
            for name in ("q_ref","dq_ref","sample_idx"):
                if not np.array_equal(rec[name],train[0][name]):
                    raise ValueError("This adapter expects identical commands on all repeats")
        train=train[0]
    u=jnp.column_stack((train["q_ref"],train["dq_ref"]))
    ix=jnp.asarray(train["sample_idx"])
    ticks=jnp.arange(1,int(np.diff(train["sample_idx"]).max())+1)
    truth=nominal(not pd_only)
    initial=.8*truth
    def physical(theta):
        return jnp.asarray(initial)*jnp.exp(theta["relative_log"])
    def change(theta,model):
        return model if pd_only else model.replace(dof_armature=physical(theta)[12:])
    # The logger stores one measurement per 35 or 36 commands.
    def interval(theta,d,state,model):
        params=physical(theta)
        gains=p._replace(kp=params[:6],kd=params[6:12])
        i=state.time_index
        first=ix[i]
        last=ix[i+1]
        def tick(carry,j):
            q,v,vm=carry
            target=u[j]
            q1,v1,_=rv2sq.step(model,template,gains,q,v,target[:6],target[6:],
                                feedback=(q,vm),method="rk1")
            nxt=(q1,v1,(q1-q)/model.opt.timestep)
            return jax.tree.map(lambda a,b:jnp.where(j<=last,a,b),nxt,carry),None
        vm=jnp.where(d.time==0,d.qvel,d.ctrl[:6])
        (q,v,vm),_=jax.lax.scan(jax.checkpoint(tick),(d.qpos,d.qvel,vm),first+ticks)
        return d.replace(qpos=q,qvel=v,ctrl=d.ctrl.at[:6].set(vm),
                         time=d.time+(last-first)*model.opt.timestep)
    interval.birdy=True
    loss,_,components=generate_loss_train_functions(m,template,change,interval,qpos_scale=1.)
    def args(batch):
        return [batch[k] for k in ("qpos_hist","qvel_hist","qact_hist","qact_ctrl","control",
                                   "qpos_next","qvel_next","time_index")]
    def split(t,b):
        return components(t,*args(b))
    cfg=SimpleNamespace(train=TrainConfig(seed=seed,max_iter=steps,batch_size=64,
            learning_rate=.025 if lr is None else lr,learning_rate_final=.0025 if lr is None else None),logging=LoggingConfig(log_every=1,checkpoint_every=steps),
            experiment=ExperimentConfig(name="RV2SQ"))
    def subset(split):
        return jax.tree.map(lambda x:x[jnp.linspace(0,len(x)-1,64,dtype=int)],split.data)
    validation=subset(loader.val)
    with (out/"scalars.csv").open("w") as log:
        logger=SimpleNamespace(add_scalar=lambda key,val,i: print(i,key,float(val),sep=",",file=log))
        best,info=fit_adam(cfg=cfg,loader=loader,init_params={"relative_log":jnp.zeros(len(initial))},
            loss_for_batch=lambda t,b:loss(t,*args(b)),split_loss=split,train_eval=subset(loader.train),
            log_validation=lambda t,i:float(split(t,validation)[0]),run_dir=out,logger=logger,
            task_name="RV2SQ",layout=None,change_model=change,mjx_model=m,device=jax.devices()[0])
    return score(train,truth,initial,np.asarray(physical(best)),parameters="Kp,Kd" if pd_only else "Kp,Kd,Ia",
                 horizon=horizon,learning_rate=cfg.train.learning_rate, batch_size=cfg.train.batch_size,
                 updates=info["epochs_ran"],best_validation_mse=info["best_loss"])
