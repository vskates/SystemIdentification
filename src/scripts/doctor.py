"""Non-destructive Linux preflight, with a real headless MJX dynamics call."""
import argparse, platform, shutil, sys, subprocess, importlib.util
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--require',choices=['cpu','cuda'])
args=p.parse_args()
if not (3,10) <= sys.version_info[:2] <= (3,12):
    raise SystemExit('Нужен Python 3.10–3.12')
print(platform.platform(),sys.version.split()[0],platform.machine())
for exe in ('git-lfs','gcc','g++','octave-cli','nvidia-smi','nvcc'):
    print(f'{exe:13}',shutil.which(exe) or '—')
if shutil.which('nvidia-smi'):
    subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv'])
missing=[s for s in ('mujoco','jax','optax','torch','numpy','scipy','h5py','transforms3d','pandas','cmaes') if not importlib.util.find_spec(s)]
if missing:
    raise SystemExit('Отсутствуют '+', '.join(missing)+'. Выполните ./install.sh')
import jax, torch, mujoco, numpy as np
from mujoco import mjx
from adapters import trajid, simpler, hybrid
from adapters.merit_load import library
from adapters.rv_replay import build
from adapters.common import XML
print('MuJoCo',mujoco.__version__,'JAX',jax.__version__,jax.devices(),'PyTorch',torch.__version__)
if args.require=='cuda' and (not torch.cuda.is_available() or jax.default_backend()!='gpu'):
    raise SystemExit('CUDA недоступна для JAX или PyTorch. Проверьте драйвер либо выберите ./install.sh --cpu.')
if args.require=='cuda':
    torch.ones(1, device='cuda').sum().item()
if args.require=='cpu' and (jax.default_backend()!='cpu' or torch.version.cuda is not None):
    raise SystemExit('Для профиля CPU требуется среда с PyTorch и JAX для CPU.')
library()
build()
m=mujoco.MjModel.from_xml_path(str(XML))
assert m.nq==6
simple=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>')
model=mjx.put_model(simple)
new=mjx.step(model,mjx.make_data(model))
if not np.isfinite(np.asarray(new.qpos)).all():raise RuntimeError('MJX smoke test')
print('RV-2SQ, TUDOR, MJX OK')
