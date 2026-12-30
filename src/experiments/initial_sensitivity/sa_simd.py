from pathlib import Path
import os
"""Vectorized version of SIMPLER search + upstream/sa/simulated_annealing/sa.py.
Reuse only identical rig solves. Each record has independent objective, state, best state and bounds.
Start 25 is a full 1920-proposal control against an archived official run.
"""
from simd import z,errors,here,np,sys,time
import random
out=Path(os.environ.get('SPAN_WORK',here/'runs/initial_sensitivity'))
def fit(starts):
    t0=time.time();rng=random.Random(42)
    initial=np.stack([z['g0'][s] if s<25 else .8*z['g'] for s in starts])
    initial=np.repeat(initial,52,axis=0)
    best=initial.copy()
    steps=640
    refs=None
    if 25 in starts:
        refs=np.loadtxt(here/'runs/standard_repeats/simpler-n1-s42/evaluations.csv',delimiter=',')
        control=52*starts.index(25)
    maxloss=0
    for rd in range(3):
        radius=initial*(.5/(2**rd))
        lo,hi=np.maximum(best-radius,initial*.1),best+radius
        x=(best-lo)/(hi-lo)
        for i in range(steps):
            if i==0: cand=x.copy()
            else:cand=np.clip(x+np.array([rng.random()-.5 for _ in range(12)]),0,1)
            p=lo+(hi-lo)*cand
            vals,idx=np.unique(p,axis=0,return_inverse=True)
            losses=errors(vals,idx.reshape(-1))
            if refs is not None:
                ref=refs[rd*steps+i]
                np.testing.assert_allclose(p[control],ref[3:],atol=1.e-10,rtol=1.e-13)
                maxloss=max(maxloss,abs(losses[control]-ref[0]))
                assert maxloss<1.e-12
            if i==0:
                e=losses.copy(); be=losses.copy();best=p.copy()
            else:
                t=1.5*((steps-i+1)/steps)
                accept=rng.random()<np.exp((e-losses)/t)
                x[accept]=cand[accept]; e[accept]=losses[accept]
                take=losses<be
                best[take]=p[take]; be[take]=losses[take]
            if i%80==79 or i in (0,9):
                print(rd,i,'solves',len(vals),'time',round(time.time()-t0,1),'loss',be.mean(),'max control error',maxloss,flush=True)
                np.savez(out/f'simd_{starts[0]:02d}_checkpoint.npz',rd=rd,i=i,lo=lo,hi=hi,x=x,e=e,best=best,be=be)
    for k,s in enumerate(starts):
        sel=slice(52*k,52*(k+1))
        np.savez(out/f'sa_{s:02d}.npz',est=best[sel],loss=be[sel],control_loss_delta=maxloss)
if __name__=='__main__':fit(list(range(int(sys.argv[1]),int(sys.argv[2]))))
