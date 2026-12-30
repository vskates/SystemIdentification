"""Use SIMPLER pose loss and annealing directly, substituting only the RV2SQ rollout."""
import random
from types import SimpleNamespace
import numpy as np
from transforms3d.quaternions import mat2quat
from upstream.simpler.tools.sysid.sysid import pose_error, search
from .common import nominal, simulate, score
from data.birdy_inputs import pose


def poses(r,R):
    return [SimpleNamespace(p=x,q=mat2quat(rot)) for x,rot in zip(r,R)]


def mean_pose_loss(predicted,r,R):
    """Vectorized SIMPLER pose_error for aligned repeats of one command sequence."""
    dr=np.linalg.norm(r-predicted[0],axis=-1)
    da=np.arcsin(np.clip(np.linalg.norm(R-predicted[1],axis=(-2,-1))/(2*np.sqrt(2)),0,1))
    return (dr+da).mean(),dr.mean(),da.mean()


def fit(train,val,out,steps,seed,*,round_budgets=None,replay=None):
    random.seed(seed)
    truth=nominal()
    initial=.8*truth
    best=initial.copy()
    if replay is None: replay=simulate
    if isinstance(train,list):
        # A single deterministic rollout suffices for identical inputs and initial states.
        for rec in train[1:]:
            for k in ("q_ref","dq_ref","sample_idx","q0","dq0"):
                if not np.array_equal(rec[k],train[0][k]):
                    raise ValueError("This adapter expects identical commands on all repeats")
        r=np.stack([a["r"] for a in train])
        R=np.stack([a["R"] for a in train])
        train=train[0]
        def objective(q):
            return mean_pose_loss(pose(q),r,R)
    else:
        observed=poses(train["r"],train["R"])
        def objective(q):
            return pose_error(poses(*pose(q)),observed)
    def evaluate(record,kp,kd,log):
        q=replay(record,np.r_[kp,kd])
        err,pos,rot=objective(q)
        with log.open("a") as f:
            print(err,pos,rot,*kp,*kd,sep=",",file=f)
        return err
    args=SimpleNamespace(robot="rv2sq",log_path=out/"evaluations.csv",cooling_steps=steps)
    budgets=round_budgets or [steps]*3
    for rd,limit in enumerate(budgets):
        radius=initial*(.5/(2**rd))
        lo,hi=best-radius,best+radius
        lo=np.maximum(lo,initial*.1)
        opt,kp,kd=search(train,args,evaluate,best[:6],best[6:],lo[:6],hi[:6],lo[6:],hi[6:],limit)
        # The pinned continuous annealer consumes one draw per gain plus one for acceptance.
        # Align the next round with the full run when a prefix was requested.
        for _ in range((steps-limit)*(len(best)+1)):
            random.random()
        best=np.r_[kp,kd]
        print("round",rd+1,"best pose loss",opt.best_energy,flush=True)
    return score(train,truth,initial,best,parameters="Kp,Kd",rounds=3,
                 round_budgets=budgets,evaluations=sum(budgets),best_pose_loss=opt.best_energy)
