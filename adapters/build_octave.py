"""Optional compilation of the published MATLAB scalar expressions, not of the estimator."""
import re
import subprocess
from pathlib import Path
src = Path("models/rv2sq/birdy")
out = Path(".deps/mex")
out.mkdir(parents=True, exist_ok=True)
inc = next(Path(".deps/octave/usr/include").glob("octave-*/octave"))
for name, dims in [("Inertia_M_Beta", (6,6)), ("CorCen_h_Beta", (6,1)), ("Regressor_Y", (6,52))]:
    name += "_RV2SQ"
    body = (src / (name+".m")).read_text().strip().splitlines()[7:]
    lines = ["#include <mex.h>", "#include <math.h>", "#define pi M_PI",
             "void mexFunction(int nl,mxArray **pl,int nr,const mxArray **pr){"]
    for line in body:
        key, val = line.strip().rstrip(";").split(" = ")
        val = re.sub(r"in(\d+)\((\d+)(?:,:)?\)", r"mxGetPr(pr[\1-1])[\2-1]", val)
        val = re.sub(r"(\w+)\.\^2",r"(\1*\1)", val).replace(".*","*").replace("./","/")
        val = re.sub(r"(\(t\d+-t\d+\)|t\d+)\.\^([23])",r"pow(\1,\2)",val)
        assert "^" not in val, val[:100]
        if key in ("M","h","Y"):
            val = val.removeprefix("reshape(").split("],[")[0].strip("[]").replace(";",",")
            assert len(val.split(","))-val.count("pow(") == dims[0]*dims[1]
            lines += ["double arr[]={"+val+"};",f"pl[0]=mxCreateDoubleMatrix({dims[0]},{dims[1]},mxREAL);",
                      "for(int i=0;i<sizeof(arr)/sizeof(double);i++) mxGetPr(pl[0])[i]=arr[i];"]
        else:
            lines.append("double "+key+"="+val+";")
    c=out/(name+".c")
    c.write_text("\n".join(lines+["}"]))
    subprocess.run(["gcc","-O2","-fPIC","-shared",f"-I{inc}",str(c),"-o",str(c.with_suffix(".mex")),"-lm"],check=True)
