"""Paired replay of timing-aware early decisions from archived tick-12 prefixes."""
from wake26 import *
from core import choose
from transfer8 import realized
from ceiling26 import last
import importlib
def run(j,module,model,new):
    power()
    k,row,spec,A=dataset(j)
    opt=choose(k.vector,model)
    path=WORK/('dev'if j<50 else 'hold')
    old=row['new']['score']
    if j>=100:
        ref=json.loads((WORK/'verified'/f'{j}.json').read_text())['base']['score']
    else:ref=new[j]['score']
    net=module.first_graph(k)
    if net is None:return dict(j=j,error='no plan')
    times=[]
    before=gc.get_threshold();gc.set_threshold(24000,10,10)
    for t in range(3,13):
        c=time.process_time()
        module.process(net,t)
        times.append(time.process_time()-c)
    if not net.ready:return dict(j=j,error='no net')
    delta=[];active=[];changed=[]
    c=time.process_time()
    with np.load(path/f'{j}_12.npz') as tbl:
        for i,(a,l) in enumerate(zip(tbl['a'].tolist(),tbl['lengths'].tolist())):
            motions=tuple(divmod(x,6)for x in a[:l])
            assert list(A[:12,i])==a[:12],(j,i)
            z=tuplez(row['initial'][i]);n=0
            for x,y in motions[:12]:z,r=step(k,z,x,y);n+=r
            prior=motions[12:]
            updated=net.improve(z,prior,388,opt)
            if updated is prior:delta.append(0);continue
            score=n+realized(k,z,updated,388,opt)
            delta.append(score-ref[i]);active.append(score-old[i]);changed.append(i)
    times[-1]+=time.process_time()-c
    gc.set_threshold(*before)
    print(j,row['f'],'gain',sum(delta),'vs previous',sum(active),'down',sum(x<0 for x in delta),'changed',len(changed),'states',len(net.states)//1000,'cpu',round(sum(times),3),'peak',round(max(times),3),'mem',mem()[2],flush=True)
    return dict(j=j,f=row['f'],earlier=sum(active),delta=delta,changed=changed,net=len(net.states),total=sum(times),peak=max(times),entry=module.first_plan(k),times=times)
if __name__=='__main__':
    name,save,*ids=sys.argv[1:]
    m=importlib.import_module(name);out=WORK/(save+'.json')
    data=json.loads(out.read_text())if out.is_file()else {}
    with np.load(BASE/'model.npz')as f:model=dict(f)
    new=last()
    for j in list(map(int,ids)) or [*range(0,50),*range(100,150)]:
        if j%5==4 or str(j)in data:continue
        clear()
        data[str(j)]=run(j,m,model,new)
        out.write_text(json.dumps(data))

