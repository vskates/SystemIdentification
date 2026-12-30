"""Recreate or verify the fixed TUD01 payload-200 g experiment, indexed by repetition."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from scipy.io import loadmat

DIGEST='ff3cc0d9aa546b782d0f36b319595ff3e6ee243a506c82d6224c9e8117af7be0'
DEFAULT=Path(__file__).with_name('MERIt_TUD01_200g_offline.npz')

def convert(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('Expected the original TUD01_payload_200.mat from MERIt')
    d=loadmat(path,simplify_cells=True)['experimentData']
    order=np.argsort(d['ExperimentName'])
    ids=np.asarray(d['ExperimentName'],dtype=str)[order]
    np.testing.assert_array_equal(ids,[f'Rep. {i:03d}' for i in range(1,11)])
    np.testing.assert_allclose(np.asarray(d['Ts'],float),.01)
    y=np.stack(d['OutputData'][order])
    u=np.stack(d['InputData'][order])
    if y.shape!=(10,8000,16) or u.shape!=(10,8000,3):raise ValueError('Unexpected TUD01 layout')
    return dict(rep_id=ids,split=np.array(['train']*6+['val']*2+['test']*2),time_s=np.arange(8000)*.01,
                q_ref=u,q=y[:,:,:3],dq=y[:,:,3:6],current_A=y[:,:,6:9],
                strain_um_per_m=y[:,:,9:13],ddq_noisy=y[:,:,13:16],
                joint_number=np.arange(1,4),strain_order=np.array(['eps21','eps22','eps31','eps32']),
                payload_kg=.2,fs_Hz=100.,source_input_names=np.array(d['InputName'],str),
                source_output_names=np.array(d['OutputName'],str),source_input_units=np.array(d['InputUnit'],str),
                source_output_units=np.array(d['OutputUnit'],str),source_file=path.name,source_sha256=DIGEST,
                source='J. Malzahn and T. Bertram, MERIt – A Multi-Elastic-Link Robot Identification Dataset, TU Dortmund, TUD01, 200 g. https://rst.etit.tu-dortmund.de/storages/rst-etit/r/Media_Forschung/Robotik/Leichtbau/Downloads/MERIt_Documentation.pdf',
                readme="Реальные записи TUDOR без активного подавления колебаний. Данные не фильтровались и не обрезались. Предложенное разбиение по именам Rep., независимо от порядка записей в MAT. Все сигналы имеют форму (запись, отсчёт, канал). time_s — относительное время с начала каждой записи. q_ref — заданные углы, q — измеренные углы в рад, dq — угловые скорости в рад/с, current_A — токи в А, strain_um_per_m — показания тензодатчиков в мкм/м в порядке strain_order, ddq_noisy — зашумлённые угловые ускорения суставов в рад/с². Суставы 2 и 3 движутся, первый удерживается неподвижным. Столбцы тока соответствуют суставам 1, 2, 3. Измеренных моментов и ускорения конца звена в файле нет. По данным документации MERIt на стр. 4 номинальная оценка электромагнитного момента двигателя в Н·м равна current_A * [0.0448, 0.0448, 0.0129]. Момент на выходе редуктора потребует учёта передачи. Обозначения eps21 и т. п. относятся к деформации, не к малому параметру модели. Пример выбора данных с NumPy: a = np.load('MERIt_TUD01_200g_offline.npz', allow_pickle=False), затем a['q_ref'][a['split']=='train', :, 1:3].")

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mat',type=Path)
    ap.add_argument('--out',type=Path,default=DEFAULT)
    ap.add_argument('--verify',action='store_true')
    a=ap.parse_args()
    ref=convert(a.mat)
    if a.verify:
        with np.load(a.out,allow_pickle=False) as archive:
            for k,value in ref.items():
                if k=='readme': continue
                if k=='time_s':np.testing.assert_allclose(archive[k],value,rtol=0,atol=5e-14)
                else:np.testing.assert_array_equal(archive[k],value,err_msg=k)
        print('OK: 10 x 8000, all 19 input / output channels, units, timing, IDs, split and MAT digest.')
    else:
        with a.out.open('xb') as f:np.savez_compressed(f,**ref)
        print(a.out)
