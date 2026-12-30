"""Generate native double precision calls to the 3 BIRDy symbolic functions.
The MATLAB translation follows adapters/build_octave.py. Run from this directory.
"""
import re, subprocess
from pathlib import Path
src=Path('../../models/rv2sq/birdy')
lines=['#include <math.h>','#include <string.h>','#define pi M_PI','static const double geo[]={0,0,0,0,0,0,.295,0,0,.27,0,.07,0,0,.23,-.05},g[]={0,0,9.81};']
for name,fn,inputs in [('Inertia_M_Beta','mass',['q','geo','p']),('CorCen_h_Beta','bias',['q','v','geo','g','p']),('Regressor_Y','reg',['q','v','a','geo','g'])]:
    lines.append('static void '+fn+'('+','.join('const double *'+a for a in inputs if a not in ['geo','g'])+',double *out){')
    for line in (src/(name+'_RV2SQ.m')).read_text().strip().splitlines()[7:]:
        key,val=line.strip().rstrip(';').split(' = ')
        val=re.sub(r"in(\d+)\((\d+)(?:,:)?\)", lambda m:inputs[int(m[1])-1]+'['+str(int(m[2])-1)+']',val)
        val=re.sub(r"(\w+)\.\^2",r"(\1*\1)",val).replace(".*","*").replace("./","/")
        val=re.sub(r"(\(t\d+-t\d+\)|t\d+)\.\^([23])",r"pow(\1,\2)",val)
        assert '^' not in val
        if key in ['M','h','Y']:
            val=val.removeprefix('reshape(').split('],[')[0].strip('[]').replace(';',',')
            lines+=['double array[]={'+val+'};','memcpy(out,array,sizeof(array));']
        else: lines+=['double '+key+'='+val+';']
    lines+=['}']
lines.append(Path('rk1.c').read_text())
Path('didim_generated.c').write_text('\n'.join(lines))
subprocess.run('gcc -O3 -march=native -ffp-contract=off -fPIC -shared didim_generated.c -lm -o libdidim.so'.split(),check=True)
