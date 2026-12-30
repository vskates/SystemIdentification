"""Call BIRDy in Octave, preserving the original WLS loop."""
import os, subprocess
import numpy as np
from scipy.io import savemat, loadmat


def fit(train, val, out, steps, seed):
    src, dst = out/"signals.mat", out/"estimate.mat"
    savemat(src,dict(t=train["t"],qref=train["q_ref"].T,dqref=train["dq_ref"].T,
                     ddqref=train["ddq_ref"].T,tau=train["tau"].T,qm=train["q"].T,maxit=float(steps)))
    subprocess.run([os.environ.get("OCTAVE","octave-cli"),"-qf","adapters/didim.m",src,dst],check=True)
    x=loadmat(dst, squeeze_me=True)
    return dict(initial=x["initial"],estimate=x["estimate"],truth=x["beta"],
                q_before=x["pred"][:,:,0],q_after=x["pred"][:,:,1],
                updates=x["history"].shape[1]-1, stop_flag=int(x["flag"]),parameters="beta")
