from pathlib import Path
import os,sys,time
HERE=Path(__file__).resolve().parent
V30=HERE.parents[1]
V29=V30.parent/'lab4-v29'
sys.path.insert(0,str(V29/'build'))
import common29
os.environ['TEMP']=os.environ['TMP']=str(V30/'temp')
import spot29
from spot29 import bench25,locator,getroster,terrain,retire,np,read,bob
from common29 import save,budget
sys.path.insert(0,str(HERE))
agent,ref,src=spot29.init('islet+quay30test')
bench25.file=locator
import dockplus26
assert dockplus26.Bay.__name__=='Reach'
total=time.perf_counter()
res={}
for g in sys.argv[1:] or ['ppo']:
    for r in range(4,40,5):
        if time.perf_counter()-total>104 or (V30/'temp/PAUSE').exists():break
        m,roster=getroster('dev',r)
        spec=terrain(m)
        bench25.public=lambda:{m:spec}
        before=[];after=[]
        for name in sorted(roster[g]):
            f=V29/'studies/portage29dev/islet'/f'{r}-{name}.json'
            d=read(f);assert d['cfg']['peer']==spot29.sha(locator(m,name))
            z,_=bench25.run_one(agent,bob if name in spot29.BC else bench25.Local,m,name,d['cfg']['n'],d['cfg']['seed'],False)
            before.extend(np.ravel(d['orders']).tolist())
            after.extend(np.ravel(z['orders']).tolist())
        delta=np.array(after)-np.array(before)
        print(r,m,g,len(after),'gain',delta.sum(),'wins',int((delta>0).sum()),'loss',int((delta<0).sum()),'sec',round(time.perf_counter()-total,2),flush=True)
        res[f'{r}-{g}']={'r':r,'m':m,'name':g,'before':before,'after':after,'ref':ref,'code':spot29.sha(HERE/'quay30.py')}
        save(HERE/f'python-{g}.json',{k:v for k,v in res.items() if v['name']==g})
        agent.sessions=[]
        retire(src)
for g in {x['name']for x in res.values()}:
    before=np.concatenate([x['before']for x in res.values()if x['name']==g]);after=np.concatenate([x['after']for x in res.values()if x['name']==g])
    print(g,len(before),before.mean(),after.mean(),int((after-before).sum()),int((before==0).sum()),int((after==0).sum()),flush=True)

