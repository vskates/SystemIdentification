"""Compare rows, units-sensitive decimal formatting and order against the TeX report."""
import json,re,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def clean(s):
    s=s.strip().replace(r'\enspace','').replace(r'\na','–').replace('--','–').replace(r'\%','%')
    return re.sub(r'\\textbf\{(.*?)\}',r'\1',s).strip()
def rows(block):
    body=block.split(r'\midrule',1)[1]
    return [[clean(c) for c in row.split('&')] for line in body.splitlines() if '&' in line
            for row in [line.split(r'\\')[0]]]
def check():
    src=(ROOT/'docs/results.tex').read_text()
    expected=[rows(block) for block in re.findall(r'\\begin\{tabular\*\}(.+?)\\end\{tabular\*\}',src,re.S)]
    with tempfile.TemporaryDirectory() as tmp:
        def run(*args):
            d=Path(tmp)/str(len(list(Path(tmp).iterdir())))
            subprocess.run(['./launch','--reference','--out',str(d),*args],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
            return json.loads((d/'tables.json').read_text())
        data=run()
        names=['1','1-R','2','2-R','split','3','3-drive','4','5','6','7']
        assert list(data)==names
        for key,want in zip(names,expected,strict=True):
            actual=data[key][1:]
            assert actual==want,(key,actual,want)
        group=run('1.2','1.3','1.1')
        assert group=={k:data[k] for k in ('1','1-R')}
        pair=run('2.3','1.2')
        assert list(pair)==names[:4]
        for k in pair:assert pair[k][1:]==data[k][-1:]
        assert list(run('4.5'))==['7']
        assert list(run('4.3','--dataset','merit'))==['6']
        assert list(run('3.1'))==names[4:9]
        assert list(run('1.3','--sensitivity','skip'))==['1']
        print('OK:',len(names),'tables,',sum(map(len,expected)),'rows, all cells and method filters')
if __name__=='__main__':check()
