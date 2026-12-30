"""Re-use the matching 25 initial vectors in the authors' MCS-RV2SQ-1-2 archive (Zenodo 4679467)."""
import h5py
import numpy as np
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
here=Path(__file__).resolve().parent
models=here.parents[1]/'models/rv2sq'
with h5py.File(sys.argv[1]) as h:
    s=h['results_DIDIM/benchmarkSettings']
    assert float(s['sdOfInitialEstimates'][0,0])==.15
    p0=s['Initial_Beta'][()]
    x0=s['Initial_Xhi'][()]
    p=s['Beta_obj'][()].reshape(-1)
    assert p0.shape==(25,52) and x0.shape==(25,78)
    np.testing.assert_allclose(p,np.loadtxt(models/'beta.txt'),rtol=1.e-12)
    np.testing.assert_array_equal(p0,h['results_DIDIM/Betas_iteration'][0,:,0,:].T)
root=ET.parse(models/'rv2sq.xml')
g=np.concatenate([np.fromstring(root.find(f".//numeric[@name='{name}']").get("data"),sep=' ') for name in ['Kp','Kd']])
rng=np.random.default_rng(20261229)
g0=g[None,:]*(1+.15*rng.standard_normal((25,12)))
assert g0.min()>0
np.savez(here/'starts.npz',p0=p0,x0=x0,p=p,g=g,g0=g0)
print(g0.min(axis=0)/g,g0.max(axis=0)/g)
