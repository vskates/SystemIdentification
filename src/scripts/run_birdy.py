"""Fit the published group 1 comparison and save errors per recording."""
import argparse, os, subprocess, sys
from pathlib import Path
import numpy as np

def run(method, out, octave=False):
    with np.load('data/rv2sq_standard.npz') as data:
        q=data['q']
    if method=='didim':
        dest=out/'didim-final'
        ids=np.arange(2,52)
        if octave:
            from adapters.didim import fit
            from data.birdy_inputs import inputs
            dest.mkdir(parents=True, exist_ok=True)
            result=fit(inputs('didim',0),None,dest,9,42)
            pred=result['q_after']
            np.savez(dest/'fit.npz',**result)
        else:
            folder=Path('experiments/initial_sensitivity')
            subprocess.run([sys.executable,'build_didim.py'],cwd=folder,check=True)
            from experiments.initial_sensitivity import didim
            truth=didim.z['p']
            hist=didim.fit(0,.8*truth)
            pred=didim.replay(hist[-1])
            dest.mkdir(parents=True,exist_ok=True)
            np.savez(dest/'fit.npz',initial=hist[0],estimate=hist[-1],truth=truth,history=hist,q_after=pred)
        np.savez(dest/'test.npz',errors=np.sqrt(np.mean((pred-q[ids])**2,axis=(1,2))),ids=ids)
        return
    os.environ['BIRDY_OUT']=str(out/'standard_repeats')
    from experiments import birdy_repeats as experiment
    experiment.prepare()
    if method=='simpler':
        from adapters.rv_replay import build
        build()
    for seed in experiment.SEEDS:
        experiment.run_one((method,4,seed))
        d=experiment.BASE/f'{method}-n4-s{seed}'
        ids=np.array(experiment.TEST)
        with np.load(d/'fit.npz') as a:
            err=np.sqrt(np.mean((a['q_after']-q[ids])**2,axis=(1,2)))
        np.savez(d/'test.npz',errors=err,ids=ids)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=['trajid','didim','simpler'])
    p.add_argument('out',type=Path)
    p.add_argument('--octave',action='store_true')
    a=p.parse_args()
    run(a.method,a.out,a.octave)
