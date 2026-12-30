"""Reproducibly isolate upstream NN + FFT without starting their KUKA training script."""
from pathlib import Path
import hashlib

def pinned(path,sha):
    raw=Path('upstream',path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError(path)
    return raw.decode()

if __name__=='__main__':
    source=pinned('roblue/roblue/roblue.py','ecfbbf4c6834d5cf07f6c14f219dbd26167417e6ac0a819c90ab1b2fbad518bf')
    deep=pinned('deepsi/deepSI/utils/torch_nets.py','bf93074cc5f0afdebc4812b0e72864d841f82f98bd9ade4e55a9c9e12d183d3f')
    fn=source[source.index('def diff_fd('):source.index('class integrator_with_intermediate_steps')]
    cls=source[source.index('class F_robust_nn('):source.index('class F_robot_sympybotics(')]
    cls=cls.replace('        from deepSI.utils import simple_res_net\n','')
    cls=cls.replace('self.robot = F_robot_sympybotics(nx,nu,params)','self.robot = params')
    cls=cls.replace('n_hidden_layers=2, activation=nn.Tanh','n_hidden_layers=1, activation=nn.ReLU')
    cls='\n'.join(line for line in cls.splitlines() if 'torch.save(' not in line)
    head='''# Modified for RV2SQ comparison. See adapters/extract_roblue.py for the exact changes.
# ha7ilm/roblue 9dd1dcb, GPL-3.0, upstream/roblue/LICENSE
# deepSI 3e56f12, BSD-3-Clause, upstream/deepsi/LICENSE
# Copyright (c) 2019-2020, Gerben Beintema. All rights reserved.
'''
    cfg='from_exp_dir=True\nexp_model_counter=6\nexp_nn_size=205\nvery_debug=False\ntgt_device="cpu"\nfilter_from=200\n'
    Path(__file__).with_name('roblue_core.py').write_text(head+deep[:deep.index('class MLP_res_block')]+cfg+fn+cls+'\n')
