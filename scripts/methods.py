NAMES = {'1.1':'TrajID-Param','1.3':'SIMPLER','1.2':'DIDIM','2.1':'NNODEs',
         '2.2':'NNAP','2.3':'PHY + ANN','3.1':'Без поправок','4.1':'Ортогональная регуляризация',
         '4.2':'WP-NODE','4.3':'GRS','4.4':'PEM–MHE','4.5':'RHONN'}
KEY = {'1.1':'trajid', '1.2':'didim', '1.3':'simpler',
       '2.1':'nnodes-sign', '2.2':'nnap', '2.3':'phyann'}

def show():
    print('Запуск         Метод                           Данные')
    for key in sorted(NAMES):
        if key in KEY:
            source = 'birdy'
        elif key == '3.1':
            source = 'merit'
        elif key == '4.5':
            source = 'tudor-sim'
        else:
            source = 'merit + tudor-sim'
        name = 'Углы и спектры деформаций' if key == '3.1' else NAMES[key]
        print(f'./launch {key}   {name:31} {source}')
