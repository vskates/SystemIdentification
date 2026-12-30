"""One formatter for fresh measurements and archived experiment outputs."""
import csv, json, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'reference'
NAMES = {'1.1':'TrajID-Param','1.3':'SIMPLER','1.2':'DIDIM','2.1':'NNODEs',
         '2.2':'NNAP','2.3':'PHY + ANN','3.1':'Без поправок','4.1':'Ортогональная регуляризация',
         '4.2':'WP-NODE','4.3':'GRS','4.4':'PEM–MHE','4.5':'RHONN'}
KEY = dict(zip(list(NAMES)[:6],['trajid','simpler','didim','nnodes-sign','nnap','phyann']))
FC=[39,46,38,36,35,37]
FV=[48,34,50,51,47,49]
INERTIA=[i for i in range(52) if i not in FC+FV]
PHYS=[INERTIA,FV,FC]
GAINS=[list(range(6)),list(range(6,12))]
def read(path):
    return json.loads(path.read_text())
def groups(m):
    if m in ('1.1','1.3'): return GAINS+[None]*3
    if m=='1.2': return [None]*2+PHYS
    return [INERTIA,FV, FC if m=='2.1' else None]
def rel(truth,est,idx):
    ids=[k for k in idx if truth[k]!=0]
    return np.abs(est[...,ids]-truth[ids])/np.abs(truth[ids])*100
def birdy(path,m):
    key=KEY[m]
    if m.startswith('1.'):
        folders=([path/'didim-final'] if m=='1.2' else
                 [path/'standard_repeats'/f'{key}-n4-s{s}' for s in (42,43,44)])
        est=[];rmse=[]
        for d in folders:
            with np.load(d/'fit.npz') as a, np.load(d/'test.npz') as b:
                truth=a['truth']; est.append(a['estimate'])
                np.testing.assert_array_equal(b['ids'],np.arange(2 if m=='1.2' else 44,52))
                rmse.append(b['errors'])
        est=np.stack(est)
        base=[1 if m=='1.2' else 4,len(rmse[0]),np.mean(rmse)*1e6]
        end=[]
    else:
        d=path/key
        with np.load(d/'fit.npz') as a:
            truth=a['truth']; est=a['estimates']
            np.testing.assert_array_equal(a['seeds'],[42,43,44])
        with (d/'details.csv').open() as f:
            rows=[r for r in csv.DictReader(f) if r['split']=='test' and r['stage']=='after']
        if sorted((int(r['seed']),int(r['record'])) for r in rows)!=[(s,i) for s in (42,43,44) for i in range(44,52)]:
            raise ValueError(f'Unexpected test split for {m}')
        base=[]
        end=[np.mean([float(r[k]) for r in rows]) for k in ('equiv_dry_Nm','q_rad','dq_rad_s')]
    md=[np.median(rel(truth,est,g).mean(0)) if g else None for g in groups(m)]
    return base+md+end

def sensitivity(path,m):
    if m.startswith('1.'):
        d=np.load(path/(NAMES[m]+'_scores.npz'))
        z=np.load(ROOT/'experiments/initial_sensitivity/starts.npz')
        truth=z['p' if m=='1.2' else 'g']
        est=d['est']
        if d['err'].shape!=(52,25,50): raise ValueError(m)
        test=[d['err'].mean(2)]
    else:
        d=np.load(path/(KEY[m].split('-')[0]+'_all.npz'))
        truth=np.load(ROOT/'experiments/sensitivity2/initial.npz')['p']
        np.testing.assert_array_equal(d['ids'],np.arange(1300))
        est=d['est'].reshape(52,25,52)
        err=d['test'].reshape(52,25,50,3).mean(2)
        test=[err[...,2],1000*err[...,0],err[...,1]]
    assert est.shape==(52,25,len(truth))
    errors=[np.median(rel(truth,est,g),axis=-1) if g else None for g in groups(m)]
    return [None if e is None else np.median(np.ptp(e,axis=1)) for e in errors+test]

def f(v,n):
    if v is None:return '–'
    if isinstance(v,str):return v
    if not math.isfinite(v):raise ValueError('Non-finite metric')
    return format(v,'.'+str(n)+'f').replace('.',',')

def render(src,out,methods,real,sim,span='saved'):
    out.mkdir(exist_ok=True,parents=True)
    lines=[]; tables={}
    def table(key,title,columns,prec,rows):
        header=columns.split('|')
        body=[[str(name)]+[f(x,n) for x,n in zip(values,prec,strict=True)] for name,values in rows]
        if not body:return
        tables[key]=[header]+body
        widths=[max(len(x) for x in col) for col in zip(header,*body,strict=True)]
        def fmt(row):return '  '.join(x.ljust(w) if i==0 else x.rjust(w) for i,(w,x) in enumerate(zip(widths,row)))
        lines.extend([title,fmt(header),'─'*len(fmt(header)),*map(fmt,body),''])
        with (out/(key+'.csv')).open('w',newline='') as stream:
            csv.writer(stream,delimiter=';').writerows(tables[key])
    for g in (1,2):
        ms=[m for m in KEY if m in methods and m[0]==str(g)]
        if not ms:continue
        one=g==1
        col='Метод|train|test|q, мкрад|Kp|Kd|p_in|b|τc' if one else 'Метод|p_in|b|τc|τсух, Н·м|q, рад|dq, рад/с'
        prec=[0,0,2,2,2,2,2,2] if one else [2,2,2,3,5,4]
        table(str(g),f'Таблица {g}. '+('RMSE углов и MdAPE параметров, %' if one else 'MdAPE параметров, % и RMSE на тесте'),col,prec,
              [(m+' '+NAMES[m],birdy(src/'birdy',m)) for m in ms])
        if span=='skip':continue
        arch=span=='saved'
        path=(REF if arch else src)/'spans'
        title='Чувствительность к инициализации. R для MdAPE (п.п.) и RMSE · 52 × 25 · '+('архив запусков' if arch else 'повторное обучение')
        table(str(g)+'-R',title,'Метод|Kp|Kd|p_in|b|τc|q, мкрад' if one else col.replace('q, рад|','q, мрад|'),
              [2]*6 if one else [2,2,2,3,3,4],[(m+' '+NAMES[m],sensitivity(path,m)) for m in ms])
    if '3.1' in methods:
        root=src/'merit'; cfg=read(root/'protocol.json')
        counts=[len(read(root/'test.json')['records'][k]) for k in ('train','validation','test')]
        labels=['Обучение','Валидация','Тест']
        targets=['Оценка параметров модели','Выбор модели среди обученных','Проверка прогноза при фиксированных параметрах']
        ids=['001–006','007–008','009–010']
        table('split','Разбиение MERIt','Выборка|Записи|Участков|Назначение',[0,0,0],
              [(a,[b,n*8000//cfg['horizon'],c]) for a,b,n,c in zip(labels,ids,counts,targets)])
        t=read(root/'test.json'); v=t['corrected']; p=v['p']
        lines.append('ε = '+f(t['epsilon']['epsilon'],5))
        nominal=['16',None,'0,7682','0,2645','0,36654','0,5904']
        a=v['ape']
        table('3','Таблица 3. Параметры звеньев и трения','Показатель|EI, Н·м²|kd, Н·с/м²|τc2+|τc2−|τc3+|τc3−',[4]*6,
          [('Номинал',nominal),('Оценка',[p[k] for k in cfg['params'][:6]]),
           ('Отклонение, %',[f(x,2) for x in [a[0],None,*a[1:]]])])
        lines.append('MdAPE = '+f(v['mdape'],2)+' %')
        table('3-drive','Коэффициенты приводов с учётом нагрузки','Сустав|J|b|c|α|Δ|v₀',[4]*6,
            [(j,[p[k] for k in (f'J{j}_eff',f'b{j}_eff',f'c{j}',f'alpha{j}',f'delta{j}',f'width{j}')]) for j in (2,3)])
        def metrics(d):return [d[k] for k in ('J','rmse_q_rad','rmse_dq_rad_s','rmse_s_um_m')]
        def score(k):return t['metrics'][k]['corrected']
        rec=score('test')['per_record']
        col='|J|q, рад|dq, рад/с|s, мкм/м'
        rows=[('Обучение, 001–006',metrics(score('train'))),('Валидация, 007–008',metrics(score('validation')))]
        rows+=[('Тест, '+i,metrics(rec['Rep. '+i])) for i in ('009','010')]
        rows+=[('Тест, 009–010',metrics(score('test')))]
        table('4','Таблица 4. Точность прогноза за 0,99 с','Записи'+col,[5,5,5,2],rows)
        table('5','Таблица 5. Прогноз при изменении массы груза','Нагрузка, г'+col,[5,5,5,2],
              [(d['payload_g'],metrics(d['corrected'])) for d in read(root/'transfer.json')])
    for kind,ms in [('real',real),('sim',sim)]:
        if not ms:continue
        d=read(src/kind/'summary.json')
        is_sim=kind=='sim'
        keys=['E_q','E_eta','q','dq','s'] if is_sim else ['q','dq','s','ac_pct']
        col='Метод|E_q, %|E_η, %|q, рад|dq, рад/с|s, мкм/м' if is_sim else 'Метод|q, рад|dq, рад/с|s, мкм/м|E_кол, %'
        table('7' if is_sim else '6','Таблица 7. Поправки и прогноз на симуляции TUDOR' if is_sim else 'Таблица 6. Прогноз на MERIt, записи 009–010',col,
              [2,2,5,5,3] if is_sim else [5,5,2,2],[(m+' '+NAMES[m],[d[m]['test']['mean'][k] for k in keys]) for m in ['3.1',*ms]])
    text='\n'.join(lines)
    (out/'tables.txt').write_text(text+'\n')
    (out/'tables.json').write_text(json.dumps(tables,ensure_ascii=False,indent=2)+'\n')
    print(text)
    return tables
