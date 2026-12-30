"""Measure feasible joint production times for layouts selected solely by geometry."""
from setup30 import *
import sys,ctypes as ct,io,argparse,ast,time,collections,math
sys.path.insert(0,str(src30('dory')))
from dynamics import initial,encode
from core import kitchen
from sparse26 import access
from selfanchor26 import programs,first_plan
from orchardplan30 import possibilities
from spot29 import terrain
from pathlib import Path
SOURCE=TOP/'lab4-v26/self/geometry25.py'
import itertools
tree=ast.parse(SOURCE.read_text(encoding='utf8'))
tree.body=[a for a in tree.body if isinstance(a,ast.FunctionDef) and a.name=='move_book']
exec(compile(tree,'geometry25.py','exec'))
lib=ct.CDLL(str(P/'archer30.dll'));driver=lib.archer
driver.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
driver.restype=ct.c_int

def observe(spec,seeds):
    ob=[initial(spec,seed)for seed in seeds]
    for o in ob[1::2]:o['players'].reverse()
    k=kitchen(ob[0])
    seats=[encode(k,o)[:2] for o in ob]
    return k,seats
def solve(k,seats,entries,cap,lag=0,gap=14,stock=2,food=2,dish=2,early=23,slack=0,depth=28):
    start=time.perf_counter()
    layout=[((c%k.w,c//k.w),''.join(u for i,u in enumerate('ops',1)if mask&(1<<i))) for c,mask in entries]
    pose,types,places,table,props,locations=move_book(k,layout)
    if len(pose)>64 or len(types)>39:return dict(status=3,states=0)
    activate=list(k.plates)+[c for c,z in entries if z&4]
    f=io.StringIO()
    print(len(pose),len(types),file=f)
    for s in pose:print(s,*(table[t]for t in k.moves[s][:5]),file=f)
    for typ,place in zip(types,places):print(typ,place,file=f)
    bounds=[min(19,min(k.link[v,p]for v in activate))for p in k.pots]
    print(len(layout),len(k.pots),food,dish,early,lag,*bounds,stock,file=f)
    for row in props:print(*row,file=f)
    orient=access(k,entries,slack)if slack>=0 else {}
    for j,g in enumerate(types):
        mask=0 if g<5 else entries[g-5][1]
        print(*orient.get(pose[j],(mask,mask)),file=f)
    print(len(seats),file=f)
    for a,b in seats:print(table[a],table[b],0,0,23,23,0,400,1,file=f)
    values=np.zeros((len(seats),depth+1),'i')
    stats=np.zeros(4,'i')
    result=driver(f.getvalue().encode('ascii'),cap,len(seats),depth,gap,values.ctypes.data,stats.ctypes.data)
    assert result in (0,1), (result,stats,entries)
    row=dict(status=result,states=int(stats[0]),arcs=int(stats[1]),frames=int(stats[2]),memory=int(stats[3]),seconds=round(time.perf_counter()-start,3))
    if result==0:
        done=(values[:,1:]<=400).sum(1)
        t=values[np.arange(len(seats)),done];nextT=values[np.arange(len(seats)),np.minimum(done+1,depth)]
        assert done.min()>0 and done.max()<depth and (t<=400).all() and (nextT>400).all(), (values,entries)
        row.update(mean=float(done.mean()),last=t.tolist(),future=nextT.tolist(),orders=done.tolist())
    return row

def test(m,spec,path,seeds,a,ref=None):
    if path.is_file():
        data=read(path);assert data['map']==spec['map_hash'] and data['seeds']==seeds
        if data.get('complete'):
            print('exists',path.name,flush=True);return
    else:
        data=dict(m=m,map=spec['map_hash'],seeds=seeds,prior=ref,results=[],kind=spec['family'],config=vars(a),
                  source=memo([P/f for f in ('archbatch30.py','archer30.dll','archer30.cpp','orchardplan30.py','opens30/bank30.hpp')]+[SOURCE]))
    k,seats=observe(spec,seeds)
    choices=possibilities(k,a.wide)
    options=list(dict.fromkeys(choices+[tuple(sorted(row[1])) for row in programs(k)]+([]if first_plan(k)is None else [first_plan(k)[0]])))
    if a.limit:options=options[:a.limit]
    start=time.perf_counter()
    for j,entry in enumerate(options):
        if j<len(data['results']):
            assert [list(z)for z in entry]==data['results'][j]['counters'];continue
        if j%4==0:budget(a.reserve)
        v=solve(k,seats,entry,a.cap,lag=a.lag,slack=a.slack)
        data['results'].append(dict(counters=entry,**v))
        if j%8==0:save(path,data)
    values=[r for r in data['results'] if r['status']==0]
    if values:
        best=max(values,key=lambda t:t['mean'])
        oracle=float(np.max(np.array([r['orders']for r in values]),axis=0).mean())
    else:best=dict(mean=-1,counters=());oracle=-1
    data.update(complete=True,best=best['mean'],oracle=oracle)
    save(path,data)
    print(path.stem,spec['family'],len(values),'of',len(options),'top',data['best'],'oracle',oracle,'start',ref,'seconds',round(time.perf_counter()-start,1),str(best['counters']),flush=True)

def main(a):
    budget(a.guard)
    root=HOME/'search/archer'/a.label
    root.mkdir(exist_ok=True,parents=True)
    if a.pool=='dev':
        for j in a.maps or [x for x in range(40)if x%5!=4]:
            doc=read(HOME/'studies/joint/dev/leansail2'/f'{j}.json')
            d=doc['cfg'];m=doc['m']
            spec=terrain(m);assert spec['map_hash']==d['layout']
            test(m,spec,root/f'{j}.json',[d['seed']+m*18793+i*5167 for i in range(d['n'])],a,doc['score'])
    else:
        import regattamap30 as trainMaps
        import atlasmake30 as charts
        keys=sorted(trainMaps.catalogue(argparse.Namespace(extra=104,families=[4,2,1,0])))
        for m in keys[a.offset::a.stride]:
            if a.maps and m not in a.maps:continue
            test(m,charts.nc.terrain(m),root/f'{m}.json',[a.seed+m*6841+i*9421 for i in range(a.n)],a)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('label');q.add_argument('--maps',nargs='+',type=int)
    for key,value in dict(pool='dev',wide=0,cap=445000,guard=3120,reserve=2490,n=8,limit=0,lag=0,slack=0,seed=612572,offset=0,stride=1).items():
        q.add_argument('--'+key,type=type(value),default=value)
    main(q.parse_args())

