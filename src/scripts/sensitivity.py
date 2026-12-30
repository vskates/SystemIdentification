"""Fresh 52 × 25 study. The input archives contain starting values only."""
import os, sys, shutil, subprocess as sp, tempfile
from pathlib import Path
import numpy as np
from tables import KEY, NAMES, ROOT, read

G1=ROOT/'experiments/initial_sensitivity'
G2=ROOT/'experiments/sensitivity2'
def command(*args,cwd=ROOT,**kw):
    sp.run(list(map(str,args)),check=True,cwd=cwd,env={**os.environ,**kw})

def first(m,work,dst,workers):
    py=sys.executable
    Q=np.load('data/rv2sq_standard.npz')['q']
    test=np.array([[i for i in range(52) if i not in (j,(j+1)%52)] for j in range(52)])
    if m=='1.2':
        command(py,'build_didim.py',cwd=G1)
        command(py,'didim.py',workers,cwd=G1)
        arrays=[np.load(work/f'didim_{i:02d}.npz') for i in range(25)]
        est=np.stack([a['est'] for a in arrays],1)
        errors=np.stack([a['err'] for a in arrays],1)
    else:
        if m=='1.1':
            if os.environ.get('SPAN_CUDA')=='1':
                cuda('rv_cuda',G1)
                command(py,G1/'traj.py',100,100,SPAN_STOP='100')
                command(py,G1/'traj_cuda.py',450,100,0,1300)
                files=sorted(work.glob('gpu_*_450.npz'))
            else:
                command(py,G1/'traj.py',int(os.getenv('SPAN_BATCH','4')),100)
                files=sorted(work.glob('traj_*.npz'))
            arrays=[np.load(f) for f in files]
            np.testing.assert_array_equal(np.concatenate([a['ids'] for a in arrays]),np.arange(1300))
            est=np.concatenate([a['est'] for a in arrays]).reshape(52,25,12)
        else:
            if 'avx2' not in Path('/proc/cpuinfo').read_text():raise SystemExit('SIMPLER 52×25 requires AVX2')
            command(py,'make_simd.py',cwd=G1)
            command(py,'sa_simd.py',0,25,cwd=G1,OMP_NUM_THREADS=str(workers))
            est=np.stack([np.load(work/f'sa_{i:02d}.npz')['est'] for i in range(25)],1)
        from adapters.rv_replay import fast,build
        from data.birdy_inputs import inputs
        build()
        rec=inputs('test',0)
        params,back=np.unique(est.reshape(-1,12),axis=0,return_inverse=True)
        loss=[np.sqrt(np.mean((Q-fast(rec,p))**2,axis=(1,2))) for p in params]
        errors=np.array(loss)[back.ravel()].reshape(52,25,52)
    err=np.take_along_axis(errors,test[:,None,:],axis=2)*1e6
    np.savez_compressed(dst/(NAMES[m]+'_scores.npz'),est=est,err=err,test=test)

def cuda(name,d):
    import torch
    if not shutil.which('nvcc') or not torch.cuda.is_available():
        raise SystemExit('SPAN_CUDA=1 requires nvcc and CUDA PyTorch. Omit it for CPU.')
    arch='sm_'+''.join(map(str,torch.cuda.get_device_capability()))
    command('nvcc','-O3','-arch='+arch,'--shared','-Xcompiler','-fPIC',name+'.cu','-o',name+'.so',cwd=d)

def cpu_trial(k):
    from experiments.hybrid_runs import train_one,Hybrid,scores,correction,training_data
    import torch
    f=WORK/f'{k:04d}.npz'
    if f.exists():return
    j=k//25
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        d=Path(tmp);train=RAW[j:j+1]
        r=train_one(NAME,train,RAW[[(j+1)%52]],CFG,1920,12,42,d,torch.tensor(STARTS[k%25]))
        net=Hybrid(NAME,training_data(train,NAME,CFG['cut']),CFG)
        net.load_state_dict(torch.load(d/'weights.pt',map_location='cpu',weights_only=True))
        net.enabled=True;net.sync()
        obs=RAW[[(j+i)%52 for i in range(2,52)]]
        e=scores(net,obs)
        dry=correction(net,obs,12).reshape(50,-1).square().mean(1).sqrt().numpy()
        np.savez(d/'trial.npz',est=r['estimate'],test=np.stack([e['q'],e['v'],dry],1))
        (d/'trial.npz').replace(f)

def second(m,work,dst,workers):
    global NAME,RAW,CFG,STARTS,WORK
    NAME=KEY[m].split('-')[0];WORK=work
    target=NAME+'_all.npz'
    if os.environ.get('SPAN_CUDA')=='1':
        for name in ['ops','narrow']:cuda(name,G2)
        command(sys.executable,G2/'run_batch.py',NAME,int(os.getenv('SPAN_BATCH','26')),0,1300,1920)
        command(sys.executable,G2/'reduce.py',NAME)
        shutil.copyfile(work/target,dst/target)
        return
    from multiprocessing import get_context
    from experiments.hybrid_runs import raw,configs,DEFAULT
    RAW=raw(DEFAULT,list(range(52)))
    CFG=configs(NAME)[read(ROOT/'experiments/group2_defaults.json')[KEY[m]]['config']]
    CFG['sign']=m=='2.1'
    STARTS=np.load(G2/'initial.npz')['p0']
    with get_context('fork').Pool(workers) as pool:
        for i,_ in enumerate(pool.imap_unordered(cpu_trial,range(1300)),1):
            if i%25==0:print(NAME,i,flush=True)
    data={'test':[],'est':[]}
    for i in range(1300):
        with np.load(work/f'{i:04d}.npz') as r:
            for k in data:data[k].append(r[k])
    np.savez_compressed(dst/target,ids=np.arange(1300),**data)

if __name__=='__main__':
    method=sys.argv[1]
    out=Path(sys.argv[2]).resolve()
    work=out/method
    work.mkdir(parents=True,exist_ok=True)
    os.environ['SPAN_WORK']=str(work)
    (first if method[0]=='1' else second)(method,work,out,int(sys.argv[3]))
