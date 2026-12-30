"""Aggregate independent fits, never average trajectories before computing scores."""
import json,csv,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
def read(p):return json.loads(p.read_text())
def stats(rows):
    vals={k:np.array([a[k] for a in rows if k in a]) for k in ('q','dq','s','s_future','ac_pct','J')}
    return {f:{k:float(fn(v)) for k,v in vals.items()} for f,fn in (
            ('mean',np.mean),('min',np.min),('max',np.max),('sd',lambda v:np.std(v,ddof=1) if len(v)>1 else 0))}
report={}
for m in ['3.1']+(sys.argv[2:] or ['4.1','4.2','4.3','4.4']):
    d=root/m
    dirs=[d] if m=='3.1' else [d/name for name in read(d/'frozen.json')]
    rows=[read(p/'test.json') for p in dirs]
    report[m]=dict(test=stats([v['metrics'] for v in rows]))
    for rec in rows[0]['records']:
        report[m][rec]=stats([v['records'][rec] for v in rows])
    if m!='3.1':
        cfg=[read(p/'selection.json') for p in dirs]
        report[m]['fit']=[dict(seed=a['seed'],stage=a['selected']['stage'],epoch=a['selected']['epoch']) for a in cfg]
        for s in ('train','validation'):
            report[m][s]=stats([v[s] for v in cfg])
        report[m]['winner']=(d/'winner').read_text().strip()
    print(m,report[m]['test']['mean'])
(root/'summary.json').write_text(json.dumps(report,indent=2))
with (root/'summary.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['method','split','metric','mean','sd','min','max'])
    for m,d in report.items():
        for s,record in d.items():
            if isinstance(record,dict) and 'mean' in record:
                for k,v in record['mean'].items():
                    w.writerow([m,s,k,v,record['sd'][k],record['min'][k],record['max'][k]])
