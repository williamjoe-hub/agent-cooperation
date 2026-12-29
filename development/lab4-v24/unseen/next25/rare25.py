"""Conditional stress test on *independently generated* terminal-ingredient kitchens."""
import resource25
if __name__=='__main__':
    resource25.wait()
from paired25 import *
from safebench25 import clean
import accelerated25 as speed
import aisle25,supply25,service22,play19,lazy25
from arena.maps import generate
from collections import Counter

def seed(n,u):
    return 40391113+241*n+359837*u
def source(n,u):
    assert 0<=n<128
    return generate('multiroom',seed(n,u))
def geometry(m):
    k=core.kitchen(initial(m,0))
    adj,steps,rows=aisle25.lanes(k)
    stationary={'O':k.onions,'B':k.plates,'X':k.goals}
    tags=[]
    for label,sites in stationary.items():
        station=sites[0]
        faces={station+d for d in steps if station+d in k.floor}
        for chain,depth,dist,has in rows:
            if len(chain)>=3 and faces.issubset(chain[:-1]) and max(depth[c]for c in faces)>=2:
                tags.append(label)
    aisle=supply25.aisle(k)
    return tags,bool(aisle and not aisle[-2])

def inspect(ns,shifts):
    groups=Counter()
    out=[]
    for u in shifts:
        for n in ns:
            m=source(n,u)
            tags,usable=geometry(m)
            if not tags:continue
            groups.update(tags)
            groups['eligible']+=usable
            out.append(dict(n=n,u=u,seed=seed(n,u),tags=tags,usable=usable))
            print(n,u,seed(n,u),tags,usable,flush=True)
    print(len(ns)*len(shifts),groups,flush=True)
    return out

def partners(n,u,group):
    if group=='bc':return BC[(n+3*u)%len(BC)]
    if group=='direct':return ('glow','jasper','quartz')[(n+u)%3]
    if group=='primitive':return ('mint','clay','luna','peach','tide')[(n+u)%5]
    if group=='test1':return TEST[(n+5*u)%len(TEST)]
    if group=='test2':return TEST[(n+7+5*u)%len(TEST)]
    if group=='rule':return RULES[(n+u)%3]
    return group

def main():
    where,offsets=sys.argv[1:3]
    ns=ranges(where)
    sections=ranges(offsets)
    root=D/'rare'
    root.mkdir(exist_ok=True)
    chosen=inspect(ns,sections)
    tag=(where+'-'+offsets).replace(':','_').replace(',','_')
    (root/f'geometry-{tag}.json').write_text(json.dumps(chosen,indent=2),encoding='utf8')
    if len(sys.argv)<4:return
    groups,variants=sys.argv[3:5]
    names=variants.split(',')
    rows={k:[]for k in names}
    ref='aisle25'
    if len(sys.argv)>5:ref=sys.argv[5]
    bench.Episode.__init__=speed.init
    bench.Agent.act_batch=speed.act
    bench.install=speed.install
    service22.load=lazy25.service
    play19.load=lazy25.policy
    os.environ['FULL']='1'
    model=bench.agent()
    os.environ.pop('FULL')
    os.environ.pop('FAST',None)
    start=time.perf_counter()
    for case in chosen:
        if not case['usable']:continue
        n,u=case['n'],case['u']
        m=source(n,u)
        bench.layout=lambda j:source(j,u)
        bench.trial=lambda j,peer,count,var:root/f'{seed(j,u)}-{peer}-{count}-{var}.dat'
        for group in groups.split(','):
            if free_virtual()<2048:
                clean()
                resource25.wait()
            who=partners(n,u,group)
            os.environ['REFERENCE']='unavailable'
            os.environ.pop('SCREEN',None)
            a=bench.run(model,n,who,2,ref)
            assert a['m']==m
            for var in names:
                os.environ['REFERENCE']=ref
                os.environ['SCREEN']='1'
                b=bench.run(model,n,who,2,var)
                assert b['m']==m
                scores=compare(a,b,group)
                for row in scores:
                    row.update(j=case['seed'],n=n,u=u,seed=case['seed'],family=m['family'])
                rows[var].extend(scores)
                print('run',n,u,case['seed'],who,var,a['scores'],b['scores'],round(time.perf_counter()-start,2),mem(),flush=True)
            if mem()[-1]>440:clean()
        clean()
    for var,data in rows.items():
        if not data:continue
        now=report(data,ref,var,groups)
        file=root/f'{tag}-{groups.replace(",","_")}-{ref}-{var}.json'
        file.write_text(json.dumps(now,indent=1),encoding='utf8')
        print(var,now['total'],flush=True)
        for group,g in now['groups']['pool'].items():print(group,g['orders'],g['win_draw_loss'],flush=True)
if __name__=='__main__':main()


