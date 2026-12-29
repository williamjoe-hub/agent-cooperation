if __name__=='__main__':
    import resource25
    resource25.wait()
"""Recompute both responders whenever an intervention may fire. Recheck inactive prefixes."""
from paired25 import *
from bench import Episode
base_trial=bench.trial
frozen=U/'release'
def destination(j,name,n,var):
    if var in ('team','v22','united24','freight24','station24'):return base_trial(j,name,n,var)
    return OUT/f'{j}-{name}-{n}-{var}.dat'

def clean():
    for mod in list(sys.modules.values()):
        if not mod or not getattr(mod,'__file__',None)or Path(mod.__file__).parent!=D:continue
        for f in list(vars(mod).values()):
            if hasattr(f,'cache_clear'):f.cache_clear()
    purge()

def actual(agent,j,name,n,ref,var):
    os.environ['REFERENCE']=ref
    if var=='v22':
        os.environ.pop('SCREEN',None)
    else:os.environ['SCREEN']='1'
    return bench.run(agent,j,name,n,var,force=bool(os.getenv('FORCE')))

def loop():
    where,groups,n,ref,vars0=sys.argv[1:6]
    n=int(n)
    os.environ.pop('FAST',None)
    data={v:[]for v in vars0.split(',')}
    begin=time.perf_counter()
    bench.trial=destination
    agent=bench.agent()
    for j in ranges(where):
        for group in groups.split(','):
            if free_virtual()<2048:
                import resource25
                clean()
                resource25.wait()
            name=name_for(j,group)
            if ref=='united24' and not base_trial(j,name,n,ref).exists():
                if not base_trial(j,name,n,'team').exists():actual(agent,j,name,n,'original','team')
                a=actual(agent,j,name,n,'team','united24')
            else:a=load(j,name,n,ref)
            for var in data:
                b=actual(agent,j,name,n,ref,var)
                data[var].extend(compare(a,b,group))
                print(j,FAMS[j%4],name,var,a['scores'],b['scores'],[x[-1][10]for x in b['traces']],round(b['cost'],3),round(b['peak'],3),mem(),round(time.perf_counter()-begin,2),flush=True)
                if mem()[-1]>410 or free_virtual()<1300:clean()
        clean()
    for var,rows in data.items():
        rep=report(rows,ref,var,groups)
        suffix=(where+'-'+groups).replace(':','_').replace(',','_')
        p=D/f'compare-{ref}-{var}-{n}-{suffix}.json'
        p.write_text(json.dumps(rep,indent=1),encoding='utf8')
        print(var,rep['total'],flush=True)
        for key,values in rep['groups']['family'].items():print(key,values['orders'],values['win_draw_loss'],values['zeroes'],flush=True)
if __name__=='__main__':loop()



