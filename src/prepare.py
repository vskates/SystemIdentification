"""Check the bundled sources and prepare the numeric RV-2SQ model for Octave."""
from pathlib import Path
import subprocess

subprocess.run(["sha256sum", "--quiet", "-c", "upstream/SHA256SUMS"], check=True)
folder = Path(".deps/compat")
folder.mkdir(parents=True, exist_ok=True)
model = Path("upstream/birdy/Utils/SymbolicModelData/RobotDescriptionFiles/RV2SQ.m")
(folder/model.name).write_text(model.read_text().replace("sym(eye(4))", "eye(4)"))
