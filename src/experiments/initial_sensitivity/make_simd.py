"""Generate a four-lane RK4 with the same forces/limits as adapters/rv_replay.c."""
from pathlib import Path
import re,numpy as np,subprocess
from xml.etree import ElementTree as ET
xml=ET.parse('../../models/rv2sq/rv2sq.xml')
def asd(a):return ','.join(str(float(i)) for i in np.ravel(a))
def get(el,name):return np.fromstring(el.get(name),sep=' ')
joints=xml.findall('.//body/joint')
pars=dict(kt=get(xml.find(".//numeric[@name='Ktau']"),'data'), fv=[j.get('damping') for j in joints],fc=[j.get('frictionloss') for j in joints],ql=[get(j,'range') for j in joints],vl=[get(j,'ctrlrange') for j in xml.findall('.//actuator/velocity')],tl=[get(j,'actuatorfrcrange') for j in joints])
s='static void accel'+Path('rv_steps.h').read_text().split('FUNC accel')[1]
s=s.replace('double','Vec').replace('sin(','_ZGVdN4v_sin(').replace('cos(','_ZGVdN4v_cos(')
s=re.sub(r'=([-+]?[0-9][0-9.e+-]*);',r'=broadcast(\1);',s)
Path('simd_acc.h').write_text('\n'.join('static const double '+k+'[]={'+asd(v)+'};' for k,v in pars.items())+'\n'+s)
subprocess.run('g++ -O3 -march=native -ffp-contract=off -fno-math-errno -fopenmp -fPIC -shared replay.cpp -lm -o replay.so'.split(),check=True)
