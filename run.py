"""One fixed BIRDy recording for fitting, a second for validation, all other repeats for testing."""
import argparse, hashlib, importlib, json, time
from pathlib import Path
import numpy as np
from data.birdy_inputs import inputs

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=["didim","trajid","simpler"])
    parser.add_argument("--data",type=Path,default=Path("data/rv2sq_standard.npz"))
    parser.add_argument("--run",type=int,default=0,help="fitting recording, indexed from zero")
    parser.add_argument("--val",type=int,default=1)
    parser.add_argument("--steps",type=int,help="max updates, or evaluations per annealing round")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--pd-only",action="store_true",help="TrajID: fit Kp and Kd with nominal armature")
    parser.add_argument("--horizon",type=int,help="TrajID: prediction steps per segment (default 6)")
    parser.add_argument("--lr",type=float,help="TrajID: constant learning rate instead of the default schedule")
    parser.add_argument("--validation-only",action="store_true",help="Score only the validation recording and leave the test recordings untouched")
    parser.add_argument("--round-budgets",type=int,nargs=3,help="SIMPLER: evaluations per round within the fixed --steps cooling schedule")
    a=parser.parse_args()
    opts={}
    if a.pd_only or a.horizon is not None or a.lr is not None:
        if a.method!="trajid": parser.error("Use --pd-only, --horizon and --lr with trajid only")
        if (a.horizon is not None and a.horizon<1) or (a.lr is not None and a.lr<=0): parser.error("Invalid horizon or learning rate")
        opts=dict(pd_only=a.pd_only,horizon=a.horizon or 6,lr=a.lr)
    steps=a.steps if a.steps is not None else dict(didim=9,trajid=100,simpler=40)[a.method]
    if a.round_budgets:
        if a.method!="simpler" or not all(2<=n<=steps for n in a.round_budgets):
            parser.error("Use --round-budgets with simpler and values between 2 and --steps")
        opts["round_budgets"]=a.round_budgets
    out=a.out or Path("runs")/a.method/time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    with np.load(a.data,allow_pickle=False) as data:
        n=int(data["n_runs"])
    if not (0<=a.run<n and 0<=a.val<n and a.run!=a.val and n>2 and steps>=2):
        parser.error("Choose distinct existing train/val runs and >=2 steps")
    train=inputs(a.method,a.run,a.data)
    val=inputs(a.method,a.val,a.data) if a.method=="trajid" else None
    result=importlib.import_module("adapters."+a.method).fit(train,val,out,steps,a.seed,**opts)
    with np.load(a.data,allow_pickle=False) as data:
        test=[] if a.validation_only else [i for i in range(n) if i not in (a.run,a.val)]
        target=data["q"][[a.val] if a.validation_only else test]
    np.savez(out/"fit.npz",**result)
    report=dict(method=a.method,dataset=str(a.data),sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),
                train=a.run,validation=a.val,test=test,seed=a.seed,steps=steps,
                split="repeats of one reference trajectory",seconds=round(time.monotonic()-start,2))
    report["scored_on"]="validation" if a.validation_only else "test"
    if a.validation_only and a.method in ("trajid","simpler"):
        from adapters.simpler import poses,pose_error,pose
        ref=inputs("simpler",a.val,a.data)
        report["validation_pose"]=float(pose_error(poses(*pose(result["q_after"])),poses(ref["r"],ref["R"]))[0])
    for k,v in result.items():
        if not k.startswith("q_"):
            report[k]=np.asarray(v).tolist()
    for stage in ("before","after"):
        y=result["q_"+stage]
        assert y.shape==target.shape[1:] and np.all(np.isfinite(y))
        report["rmse_rad_"+stage]=float(np.sqrt(np.mean((target-y)**2)))
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(out,report["rmse_rad_before"],"->",report["rmse_rad_after"],"rad")

if __name__=="__main__":
    main()
