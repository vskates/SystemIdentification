"""Install exact upstream revisions and apply the two simulator interface patches."""
import subprocess as sp
from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent)
repos = {
    "trajid": ("https://wavegit.mipt.ru/Slavoch/mjx_sysid.git","5d0db7139f9d395e37c1f7a998ba370f5105c637"),
    "birdy": ("https://github.com/TUM-ICS/BIRDy.git","4d9802f1d692815792dfb5652a3d19f1fcdaec02"),
    "simpler": ("https://github.com/simpler-env/SimplerEnv.git","eddb5690749a1e34267807c0f7b5eede323918d7"),
    "sa": ("https://github.com/nathanrooy/simulated-annealing.git","293e2b0ad88f81668e98ae104ee204d41b8b34f5"),
}
if Path("upstream/SHA256SUMS").is_file():
    # The source archive includes the adapted files, without their Git histories.
    sp.run(["sha256sum","--quiet","-c","upstream/SHA256SUMS"],check=True)
    repos={}
for name,(url,rev) in repos.items():
    repo=Path("upstream",name)
    git=["git","-C",str(repo)]
    if not (repo/".git").exists():
        repo.mkdir(parents=True,exist_ok=True)
        sp.run(git+["init","-q"],check=True)
        sp.run(git+["remote","add","origin",url],check=True)
    if sp.run(git+["rev-parse","--verify","--quiet","HEAD"],stdout=sp.DEVNULL).returncode:
        sp.run(git+["fetch","--depth=1","origin",rev],check=True)
        sp.run(git+["checkout","--detach",rev],check=True)
    if sp.check_output(git+["rev-parse","HEAD"],text=True).strip()!=rev:
        raise RuntimeError(f"Existing checkout differs: {repo}")
    patch=Path("patches",name+".patch")
    if patch.exists() and not sp.check_output(git+["diff","HEAD"]):
        sp.run(git+["apply",str(patch.resolve())],check=True)
    if sp.check_output(git+["diff","HEAD"]) != (patch.read_bytes() if patch.exists() else b""):
        raise RuntimeError(f"Unexpected edits in {repo}")
    print(name,rev,"OK")
# Disable the symbolic identity construction in the numeric-only Octave model.
folder=Path(".deps/compat")
folder.mkdir(parents=True,exist_ok=True)
src=Path("upstream/birdy/Utils/SymbolicModelData/RobotDescriptionFiles/RV2SQ.m")
(folder/src.name).write_text(src.read_text().replace("sym(eye(4))","eye(4)"))

# The unmodified group 2 sources are included with the archive.
if Path('upstream/roblue/roblue/roblue.py').is_file():
    import sys
    sp.run([sys.executable,'adapters/extract_roblue.py'],check=True)
