"""Counterfactual screenings on the development records only."""
from inspect_routes import get,D
from baseline import mem,avail,clean
from dynamics import step
from time import perf_counter,sleep
import ctypes as ct,sys,gc,json,importlib,statistics

PANEL=(2514855,3277255,3277379,3297286,3297317,2514917,2534855,3277379,3277441,2514886,3297131,3277410,2534917,3277162,3277100,3297348,3277193,3287379,3287441,2524700,2524855,3307286,3307224,2544855)
PANEL=tuple(dict.fromkeys(PANEL))
SMALL=(2514855,3277255,3277379,3297286,3297317,2514917,2534855,3277441)
OPTIONS={
 'hotter':('vault35',dict(count=2,keep=1,side=0,sh=1,repeat=1,allow=1,scale=1.36)),
 'guided':('guide38',dict(count=2,keep=1,side=0,sh=1,repeat=1,allow=1,scale=1.24)),
 'boost':('guide38',dict(count=2,keep=1,side=0,sh=2,repeat=1,allow=1,scale=1.36,weight=.24,fee=.1)),
 'lane':('lanes37',dict(sh=2,extra=1)),
 'lane2':('lanes37',dict(sh=2,extra=2,aux=True)),
 'lane3':('lanes37',dict(sh=1,extra=2,anyone=True,count=1)),
 'lane4':('lanes37',dict(sh=1,extra=1,aux=True,anyone=True,count=2)),
 'joint':('merge36',dict(sh=2,allow=0,mode=0)),
 'joint1':('merge36',dict(sh=2,allow=1,mode=1,wide=True)),
 'joint2':('merge36',dict(sh=2,allow=2,mode=2,face=True,wide=True)),
 'swap':('exchange34',dict(face=True,sh=2,near=4,swap=3)),
 'swap3':('exchange34',dict(face=True,sh=3,near=4,swap=1)),
 'face':('exchange34',dict(face=True,sh=2,swap=0)),
 'any':('vault35',dict(count=1,keep=1,side=1,sh=2,allow=1)),
 'double':('vault35',dict(count=2,keep=1,side=0,sh=1,repeat=1,allow=1)),
 'cross':('vault35',dict(count=2,keep=0,side=1,sh=2,face=True,repeat=1)),
 'open':('vault35',dict(count=2,keep=2,side=0,sh=0,items=(3,5),repeat=1,allow=2)),
 'open1':('vault35',dict(count=1,keep=2,side=0,sh=0,items=(3,5,9),repeat=0,allow=2)),
 'broad':('events30',dict(sh=3,hold=3,gap=9,lag=6)),
 'loose':('events32',dict(sh=2,gap=8,lag=3,allow=2)),
}

def commit():
    if sys.platform!='win32':return 50000
    a=(ct.c_ulonglong*16)()
    a[0]=ct.sizeof(a)
    if not ct.windll.psapi.GetPerformanceInfo(ct.byref(a),a[0]):return avail()
    return min((a[2]-a[1])*a[10]//1048576,avail())

def wait_memory():
    notified=False
    while commit()<2112:
        if not notified:print('waiting for available commit',commit(),flush=True)
        notified=True
        sleep(8)

def candidate(plan,k,z,path,guard,best):
    served=0
    for a,b in path[:guard]:
        z,d=step(k,z,a,b);served+=d
    prior=served
    if guard==0:tail=((4,4),);window=0
    else:tail=path[guard:];window=46
    val,p=plan.bridge(z,tail,400-guard,best-served,460,window,True)
    if not p:return best,0,0,0
    seen=0;both=0
    for a,b in p:
        z,d=step(k,z,a,b);served+=d
        seen+=int(bool(z[5]))
        both+=int(len(z[5])>1)
    assert served==val+prior,(served,val,prior)
    assert len(p)+guard<=400
    return served,len(p),seen,both

def trial(module,kwargs,m,ref,base,guards=(0,12,25)):
    doc,k,zs,paths=get(m)
    cost=perf_counter()
    plan=module.Plan(k,cap=90000,**kwargs)
    length=len(plan.states)
    build=round(perf_counter()-cost,3)
    rows=[]
    counters=[0,0,0,0,0,0,0]
    for i,(z,path) in enumerate(zip(zs,paths)):
        original=base['old'][i]
        target=original+max(base['later'][i],ref['late'][i])
        pure=max(original,original+base['first'][i],original+ref['first'][i])
        runs={g:candidate(plan,k,z,path,g,target if g else 0)for g in guards}
        count,t,seen,both=runs[0]
        gains=[max(0,count-target),max(0,count-pure),count-pure,max(0,runs.get(12,(0,))[0]-target),max(0,runs.get(25,(0,))[0]-target),seen,both]
        counters=[a+b for a,b in zip(counters,gains)]
        rows.append(dict(original=original,pure=pure,target=target,runs=runs))
    if hasattr(plan.net.jobs,'cache_clear'):plan.net.jobs.cache_clear()
    return dict(rows=rows,init=build,states=length,counters=counters,elapsed=round(perf_counter()-cost,3),memory=mem())

def run(name,maps,guards=(0,12,25),options=None):
    reference=json.loads((D/'n32.json').read_text())
    old=json.loads((D/'n30.json').read_text())
    module,config=options or OPTIONS[name]
    lib=importlib.import_module(module)
    dst=D/f'screen_{name}.json'
    data=json.loads(dst.read_text()) if dst.exists() else {}
    total=[0]*7
    for m in maps:
        if str(m) not in data:
            clean();gc.collect()
            wait_memory()
            result=trial(lib,config,m,reference[str(m)],old[str(m)],guards)
            data[str(m)]=result
            dst.write_text(json.dumps(data))
        result=data[str(m)]
        total=[a+b for a,b in zip(total,result['counters'])]
        print(name,m,result['states'],result['counters'],'total',total,'sec',result['elapsed'],'rss',result['memory'][0],flush=True)
    clean();gc.collect()

if __name__=='__main__':
    kind=sys.argv[1]
    if kind=='panel':boards=PANEL
    elif kind=='small':boards=SMALL
    elif kind=='open':boards=(3307224,2544855,3307286,3307410,3307193,2544793,2544886,2544824)
    elif kind=='wide':boards=list(json.loads((D/'n30.json').read_text()))
    else:boards=list(map(int,kind.split(',')))
    for name in sys.argv[2:]:run(name,boards)
