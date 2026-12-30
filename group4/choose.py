"""Freeze the validation choice and all trained replicates before evaluating any test movement."""
import hashlib,sys,json
from pathlib import Path
d,action=Path(sys.argv[1]),sys.argv[2]
def info(s):return json.loads((d/s/'selection.json').read_text())
if action=='select':
    best=min(('A','B'),key=lambda a:info(a)['validation']['score'])
    (d/'winner').write_text(best+'\n')
    print(d.name,best,info(best)['validation'],flush=True)
else:
    a=(d/'winner').read_text().strip()
    if action=='config':
        m=info(a);print(m['lr'],m['weight'],m['pem_horizon'])
    elif action in ('freeze','verify'):
        checks={}
        for name,seed in [(a,43),('s42',42),('s44',44)]:
            m=info(name)
            assert m['seed']==seed and m['method']==d.name and m['selected']['stage']!='zero'
            for k in ('lr','weight','pem_horizon','epochs','data_sha','physical_params','train_ids','val_ids'):
                assert m[k]==info(a)[k]
            assert m['model_sha']==hashlib.sha256((d/name/'model.pt').read_bytes()).hexdigest()
            checks[name]=hashlib.sha256((d/name/'selection.json').read_bytes()).hexdigest()
        if action=='freeze':(d/'frozen.json').write_text(json.dumps(checks,indent=2))
        else:assert checks==json.loads((d/'frozen.json').read_text())
        print(d.name,action,checks,flush=True)
