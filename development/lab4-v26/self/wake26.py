"""Counter choice sensitivity of early states on previous experiments."""
from lean26 import *
from exchange26 import proposals
from wave26 import collection
from stock25 import choices
from record26 import scene
def dataset(j):
    if j<100:return family(j)
    assert 100<=j<150
    f,m,ss=scene(j)
    spec=generator()(f,m)
    k=kitchen(initial(spec,ss[0]))
    row=json.loads((WORK/f'hold/{j}.json').read_text())
    row['new']=row['base']
    with np.load(WORK/f'hold/{j}.npz')as data:a=data['a']
    return k,row,spec,a
def names(k):
    tab=proposals(k)
    tab.update(collection(k))
    direct=choices(k)
    top={}
    for _,c,h,*_ in direct[:3]:
        top[c]=top.get(c,0)|(1<<h)
    tab['top']=tuple(sorted(top.items()))
    return tab
def launch(label,lo,hi,mode,cap,methods):
    path=WORK/(label+'.json');rows=json.loads(path.read_text())if path.is_file()else {}
    config={'light':(2,1,22,0,1,0,60),'one':(2,2,23,0,1,0,60),'dual':(2,2,23,0,2,0,60),'full':(3,2,23,0,3,0,60),'thin':(1,1,21,0,2,0,60)}[mode]
    for j in range(lo,hi):
        if j%5==4:continue
        power()
        k,row,spec,a=dataset(j)
        seen=set()
        for name,q in names(k).items():
            if name not in methods or not q or q in seen:continue
            seen.add(q)
            key=f'{j}_{name}'
            if key in rows:continue
            r=query(j,name,q,k,row,a,config,cap,(8,11,12,16,20,36,44))
            rows[key]=r
        path.write_text(json.dumps(rows))
        print(j,mode,len(seen),flush=True)
if __name__=='__main__':
    name,lo,hi,mode,cap,*labels=sys.argv[1:]
    launch(name,int(lo),int(hi),mode,int(cap),labels or 'top reacho reachp oos oops ooss pair_os pair_ops pair_oos buffer_ops buffer_os buffer_ret turn_ops turn_work turn_oos'.split())

