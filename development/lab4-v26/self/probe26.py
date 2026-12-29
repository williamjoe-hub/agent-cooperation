"""Static counter placement study on V25 actions from V26 seeds."""
from gatedstudy import *
from record26 import scene
from pick2 import propose
from wide25 import lines
def readj(j):
    f,m,ss=scene(j)
    spec=generator()(f,m)
    k=kitchen(initial(spec,ss[0]))
    row=json.loads((WORK/f'dev/{j}.json').read_text())
    row['new']=row['base']
    with np.load(WORK/f'dev/{j}.npz')as data:a=data['a']
    return k,row,spec,a
TICKS=(0,2,5,9,12,16,20,27,36,44,55)
def configurations(k,mode):
    if mode=='preset':
        yield 'direct',()
        for m,(r,n)in enumerate(propose(k)):yield f's{m}',r
    elif mode=='extra':
        prior=set(r for r,n in propose(k))
        for r,m in lines(k).items():
            if r not in prior and m in ('top','mix','many','oop','oos','ops','ooss','oops','opp','oss','reacho','reachs','reachp','chaintray','chainplate','multi1','multi2'):yield m,r
    elif mode=='lag':
        for m,(r,n)in enumerate(propose(k)):yield f'd{m}',r
    else:raise ValueError(mode)
def sweep(start,stop,mode='preset',dst=None):
    dst=WORK/(dst or (mode+'.json'))
    data=json.loads(dst.read_text())if dst.exists()else {}
    for j in range(start,stop):
        if j%5==4 or not (WORK/f'dev/{j}.json').exists():continue
        power()
        k,row,spec,a=readj(j)
        for name,setting in configurations(k,mode):
            key=f'{j}_{name}'
            if key in data:continue
            cfg=(3,2,23,3 if mode=='lag' else 0,3)
            r=test(j,name,setting,k,row,a,cfg,1900000,60,TICKS)
            data[key]=r
            dst.write_text(json.dumps(data))
        print(j,row['f'],[(v['method'],v.get('states',0)//1000,[sum(x) for x in v.get('delta',{}).values()])for key,v in data.items()if v['j']==j],flush=True)
if __name__=='__main__':
    a,b,mode,*extra=sys.argv[1:];sweep(int(a),int(b),mode,*extra)

