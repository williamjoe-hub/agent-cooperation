"""Stress test priority truncation with a static selection of paired shelf transfers."""
from rankquery import *
from wave26 import collection
from exchange26 import exchanges
from cadence24 import rate
def run(mode,cap,coef,label):
    path=WORK/(label+'.json')
    data=json.loads(path.read_text())if path.exists()else {}
    for j in [0,5,8,10,21,25,30,35,36,43,45,46,56,58,65,82,95,96]:
        power()
        k,row,spec,a=family(j)
        proposals=collection(k)
        proposals.update({n:q for q,n in exchanges(k).items()})
        keys=('reacho','reachs','reachp','opp','oos','ooss','pair_ops','pair_oss','buffer_ops')
        if mode=='target':
            keys={0:['opp'],5:['reachs'],8:['reacho'],10:['pair_oss','reacho'],21:['ooss'],25:['reacho'],30:['reachp'],35:['reachp'],36:['buffer_ops'],43:['reacho'],45:['oos'],46:['ooss'],56:['ooss'],58:['ooss'],65:['oss'],82:['reacho'],95:['oops'],96:['oops']}[j]
        for name in keys:
            key=f'{j}_{name}'
            if key in data or name not in proposals:continue
            beta=coef*rate(k)
            config=(3,2,23,0,3,0,beta)
            setting=proposals[name]
            v=query(j,name,setting,k,row,a,config,cap,(0,36,44,50,60))
            data[key]=v;path.write_text(json.dumps(data))
        print('done',j,flush=True)
if __name__=='__main__':
 for arg in sys.argv[1:]:
    mode,cap,coef=arg.split('_')
    run(mode,int(cap),float(coef),'rank'+arg)

