"""Compare generated states, oracle and controls, not ZIP metadata."""
import numpy as np
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
test=Path(sys.argv[1]) if len(sys.argv)>1 else root/'data/generated'
for name in ['train','validation','test','reference']:
    f=name+'.npz'
    with np.load(root/'data/sim'/f) as a,np.load(test/f) as b:
        assert set(a.files)==set(b.files)
        for k in a.files:
            if k=='rep_id':np.testing.assert_array_equal(a[k],b[k])
            else:np.testing.assert_allclose(a[k],b[k],rtol=1.e-9,atol=2.e-10,err_msg=f+' '+k)
        print(name,'OK')
