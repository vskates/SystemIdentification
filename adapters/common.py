import numpy as np
import mujoco
from rv2sq import XML
from check_trajectory import replay

def nominal(armature=False):
    m=mujoco.MjModel.from_xml_path(str(XML))
    pd=np.r_[m.numeric("Kp").data,m.numeric("Kd").data]
    return np.r_[pd,m.dof_armature] if armature else pd

def simulate(record, params):
    dt=record["t_ctrl"][1]-record["t_ctrl"][0]
    return replay(record["q_ref"],record["dq_ref"],dt,params)[record["sample_idx"]]

def score(train,truth,initial,estimate,**extra):
    return dict(truth=truth, initial=initial,estimate=estimate,
                q_before=simulate(train,initial),q_after=simulate(train,estimate),**extra)
