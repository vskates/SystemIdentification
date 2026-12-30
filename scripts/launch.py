"""Run one or several estimators with the published protocol."""
import argparse, datetime, json, os, shutil, subprocess, sys
from pathlib import Path
from methods import NAMES, KEY, show

def parse():
    p=argparse.ArgumentParser(prog='./launch', description='Идентификация роботов. Порядок таблиц соответствует docs/results.pdf.')
    p.add_argument('methods',nargs='*',metavar='ID',help='1.1 1.2 … 4.5, group1 … group4 или all')
    p.add_argument('--list', action='store_true', help='Показать методы и необходимые данные')
    p.add_argument('--reference',action='store_true',help='Пересчитать таблицы из архива без обучения')
    p.add_argument('--dataset',choices=['both','merit','sim'],default='both',help='Выбор данных для методов 4.x')
    p.add_argument('--sim-data',type=Path,default=Path('data/sim'),help='Каталог симуляции вместо ZIP из LFS')
    p.add_argument('--sensitivity',choices=['saved','train','skip'],default='saved',help='Источник R в группах 1 и 2')
    p.add_argument('--workers',type=int,default=min(6,os.cpu_count() or 1))
    p.add_argument('--octave',action='store_true',help='Оригинальная процедура DIDIM в Octave')
    p.add_argument('--out',type=Path,help='Новый каталог результатов')
    a=p.parse_args()
    if a.list:
        show()
        p.exit()
    if not a.methods and not a.reference:p.error('Укажите метод, all или --reference')
    if a.workers<1:p.error('workers >= 1')
    if a.reference and a.sensitivity=='train':p.error('Для обучения уберите --reference')
    names=set()
    for arg in (a.methods or ['all']):
        if arg=='all':names.update(NAMES)
        elif arg in ('group1','group2','group3','group4'):names.update(m for m in NAMES if m[0]==arg[-1])
        elif arg in NAMES:names.add(arg)
        else:p.error('Неизвестный метод '+arg)
    if a.dataset=='merit' and '4.5' in a.methods:p.error('Для 4.5 нужна симуляция. Используйте --dataset sim.')
    if a.dataset=='merit':names.discard('4.5')
    a.methods=[m for m in NAMES if m in names]
    a.real=[m for m in a.methods if m.startswith('4.') and m!='4.5' and a.dataset!='sim']
    a.sim=[m for m in a.methods if m.startswith('4.') and a.dataset!='merit']
    if not a.out:
        a.out=Path('runs')/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    if a.out.exists() and any(a.out.iterdir()):p.error('Нужен новый каталог --out')
    return a

def execute(out,label,*args,**env):
    log=out/'logs'/(label+'.log')
    print(f'  {label}  →  {log}',flush=True)
    with log.open('w') as stream:
        r=subprocess.run(list(map(str,args)),stdout=stream,stderr=subprocess.STDOUT,env={**os.environ,**env})
    if r.returncode:
        raise SystemExit('\n'.join(log.read_text(errors='replace').splitlines()[-15:])+f'\nОшибка в {label}, журнал {log}')

def check(a):
    from tables import ROOT, REF, read
    needed=set()
    if any(m in KEY for m in a.methods):needed.add('birdy')
    if '3.1' in a.methods:needed.add('merit')
    if a.real and 'merit' not in needed:
        import hashlib
        f=Path('data/MERIt_TUD01_200g_offline.npz')
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest()!=read(REF/'merit/protocol.json')['data_sha']:
            raise SystemExit('Для MERIt выполните ./fetch-data merit')
    if a.sim:
        if a.sim_data==Path('data/sim'):needed.add('tudor-sim')
        elif not (a.sim_data/'protocol.json').is_file():raise SystemExit('Не найден protocol.json симуляции')
    for s in sorted(needed):
        r=subprocess.run(['./fetch-data',s,'--check'],stdout=subprocess.DEVNULL)
        if r.returncode:raise SystemExit(f'Проверьте данные: ./fetch-data {s}')
    if a.octave and not shutil.which('octave-cli'):raise SystemExit('Для --octave нужны octave и octave-signal')
    if not (ROOT/'.deps/compat/RV2SQ.m').exists():raise SystemExit('Выполните ./install.sh')

def fit(a):
    from tables import read
    out=a.out
    check(a)
    for m in a.methods:
        if m not in KEY:continue
        if m[0]=='1':
            flags=['--octave'] if m=='1.2' and a.octave else []
            execute(out,m,sys.executable,'scripts/run_birdy.py',KEY[m],out/'birdy',*flags)
        else:
            execute(out,m,sys.executable,'experiments/hybrid_runs.py',KEY[m].split('-')[0],
                    '--all-seeds','--workers',str(min(a.workers,3)),'--out',out/'birdy'/KEY[m])
        if a.sensitivity=='train':
            execute(out,m+'-R',sys.executable,'scripts/sensitivity.py',m,out/'spans',a.workers)
    if '3.1' in a.methods:
        cmd=[sys.executable,'experiments/merit_load_cli.py','--out',out/'merit']
        execute(out,'3.1',*cmd,'--workers',a.workers)
        execute(out,'3.1-test',*cmd,'--test','--external','data/TUD01')
    if a.real:
        env=dict(GROUP4_OUT=str(out/'real'),GROUP4_METHODS=' '.join(a.real))
        for m in a.real:
            execute(out,m+'-merit','bash','group4/pilot.sh','--fit',**{**env,'GROUP4_METHODS':m})
        execute(out,'merit-test','bash','group4/pilot.sh','--test',**env)
        execute(out,'merit-verify',sys.executable,'group4/verify.py',out/'real')
    if a.sim:
        sim=out/'sim';sim.mkdir()
        (sim/'data').symlink_to(os.path.relpath(a.sim_data.resolve(),sim.resolve()),target_is_directory=True)
        for m in a.sim:
            execute(out,m+'-sim',sys.executable,'group4/simulation/study.py',sim,m)
        merged={}
        for m in a.sim:
            for task in ('evaluate','verify'):
                execute(out,m+'-sim-'+task,sys.executable,'group4/simulation/'+task+'.py',sim,'--only',m)
            merged.update(read(sim/('summary_'+m+'.json')))
        (sim/'summary.json').write_text(json.dumps(merged,indent=2))

def main():
    a=parse()
    from tables import REF, render
    out=a.out
    (out/'logs').mkdir(parents=True,exist_ok=True)
    (out/'arguments.json').write_text(json.dumps(vars(a),default=str,indent=2))
    if not a.reference:
        print('Обучение и тестирование')
        fit(a)
    else:print('Архив экспериментов · без повторного обучения')
    render(REF if a.reference else out,out,a.methods,a.real,a.sim,a.sensitivity)
    print('Результаты:',out)
if __name__=='__main__':main()
