import os
"""Combine numerical results without network weights."""
import numpy as np
from pathlib import Path
import sys
root=Path(os.environ.get("SPAN_WORK","runs/sensitivity2"))
for m in (sys.argv[1:] or ['phyann','nnap','nnodes']):
    block=[]
    for f in sorted(root.glob(f'{m}_????_1920.npz')):
        with np.load(f) as a:
            assert np.isfinite(a['net']).all()
            block.append({k:a[k] for k in a.files if k!='net'})
    if not block:continue
    data={k:np.concatenate([b[k] for b in block],axis=1 if k in ['trace','first'] else 0) for k in block[0]}
    n=len(data['ids'])
    assert all(np.isfinite(v).all() for v in data.values())
    np.testing.assert_array_equal(data['ids'],np.arange(n))
    assert data['test'].shape==(n,50,3) and np.all(data['test']>=0)
    assert data['est'].shape==(n,52)
    phase={'nnodes':640,'nnap':1920,'phyann':960}[m]
    val=data['trace'][-4:,:,1]
    np.testing.assert_array_equal(val.min(0),data['val'])
    np.testing.assert_array_equal((val.argmin(0)+1)*(phase//4),data['selected'])
    print(m,n,'selected steps/counts',np.unique(data['selected'],return_counts=True))
    if n==1300:
        np.savez_compressed(root/(m+'_all.npz'),**data)
