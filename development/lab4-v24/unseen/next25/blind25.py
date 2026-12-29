"""Frozen paired comparison and independent transition checks. Separate files for each condition."""
if __name__=='__main__':
    import resource25
    resource25.wait()

from paired25 import *
from safebench25 import clean
import accelerated25 as speed
import audit25,lazy25,service22,play19
from collections import Counter

def lock(root,selection,groups,models,check):
    root.mkdir(exist_ok=True)
    manifest=root/'protocol.json'
    baseline=audit25.package()
    files=['express25.py','lazy25.py','rapid25.py','carriage25.py','aisle25.py','lifetime25.py','anchor25.py',
           'blind25.py','accelerated25.py','audit25.py','paired25.py','safebench25.py']
    for var in models[4:]:
        files.append(var.partition('-')[0]+'.py')
    record=dict(baseline=baseline,maps=selection,pools=groups,controllers=models,initials=2,check=check,
        versions={f:audit25.digest(D/f)for f in files})
    if manifest.exists():
        assert json.loads(manifest.read_bytes())==record,'configuration changed'
    else:
        manifest.write_text(json.dumps(record,indent=1),encoding='utf8')
    print('config',manifest.name,len(selection),groups,models,audit25.digest(manifest),flush=True)

def episode_table(agent,j,name,n,models):
    rows=[]
    for k,var in enumerate(models):
        if k>=2:
            os.environ['SCREEN']='1'
        else:
            os.environ.pop('SCREEN',None)
        os.environ['REFERENCE']=models[k-1]if k else 'new'
        d=bench.run(agent,j,name,n,var)
        assert d['j']==j and d['name']==name and d['n']==n and d['var']==var
        rows.append(d)
    return rows

def consistency(j,who,n,d):
    name={'anchor25':'team','aisle25':'lane25-3'if j%4==3 else 'united24'if j%4!=1 else 'detour25-0'}.get(d['var'],d['var'])
    p=getfile(j,who,n,name)
    if not p.exists():return False
    prior=read(p)
    assert d['scores']==prior['scores'],(j,who,d['var'],d['scores'],prior['scores'])
    for v,(x,y)in enumerate(zip(d['traces'],prior['traces'])):
        for t,(p,q)in enumerate(zip(x,y)):
            assert p[:10]==q[:10],(j,who,d['var'],v,t,p,q)
    return True

def main():
    mode,folder,options=sys.argv[1:4]
    check=mode=='check'
    assert mode in ('check','final')
    selected=[0,7,11,13] if check else list(range(96,128))
    groups=['bc']if check else ['rule','test']
    controllers=['v22','anchor25','united24','aisle25']+([options]if options!='none'else [])
    root=D/folder
    lock(root,selected,groups,controllers,check)
    records=root/'samples'
    records.mkdir(exist_ok=True)
    bench.trial=lambda j,n,k,v:records/f'{j}-{n}-{k}-{v}.dat'
    bench.Episode.__init__=speed.init
    bench.Agent.act_batch=speed.act
    bench.install=speed.install
    service22.load=lazy25.service
    play19.load=lazy25.policy
    os.environ['FULL']='1'
    agent=bench.agent()
    os.environ.pop('FULL')
    os.environ.pop('FAST',None)
    counts={v:Counter()for v in controllers}
    comparisons={(a,b):[]for k,a in enumerate(controllers)for b in controllers[k+1:]}
    begin=time.perf_counter()
    for j in selected:
        for group in groups:
            if free_virtual()<2048:
                clean()
                resource25.wait()
            who=name_for(j,group)
            data=episode_table(agent,j,who,2,controllers)
            for d in data:
                counts[d['var']].update(audit25.verify(d))
                if check:
                    checked=consistency(j,who,2,d)
                    counts[d['var']]['checked_external']+=int(checked)
            for i,a in enumerate(data):
                for b in data[i+1:]:
                    comparisons[a['var'],b['var']].extend(compare(a,b,group))
            print(j,FAMS[j%4],who,*[sum(d['scores'])for d in data],mem(),round(time.perf_counter()-begin,1),flush=True)
            if mem()[-1]>470:clean()
        clean()
    (root/'verification.json').write_text(json.dumps(counts,indent=1),encoding='utf8')
    print('verified',counts,flush=True)
    for (base,var),rows in comparisons.items():
        for group in groups+['combined']:
            subset=rows if group=='combined'else [r for r in rows if r['pool']==group]
            data=report(subset,base,var,group)
            file=root/f'{base}-{var}-{group}.json'
            file.write_text(json.dumps(data,indent=1),encoding='utf8')
            c=data['total']
            print(group,base,var,c['orders'],c['win_draw_loss'],c['delta'],c['confidence95'],flush=True)
if __name__=='__main__':main()
