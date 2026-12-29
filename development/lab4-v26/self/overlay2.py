"""Replay the unaltered V25 prefix and compare candidate schedules episode by episode."""
from thin26 import *
from core import choose,Controller
import importlib
from slope25 import start

def run_one(j,base,module,strict=False):
    k,row,spec,A=family(j)
    opt=choose(k.vector,base)
    original=row['new']['score']
    path=[tuple(divmod(a,6) for a in v)for v in A.T.tolist()]
    states0=list(map(tuplez,row['initial']));states=states0.copy()
    count=[0]*len(path);taken=[400]*len(path)
    controllers=[Controller(opt,True,True,0)for _ in path]
    curr=0;episodes=[]
    before=gc.get_threshold()
    gc.set_threshold(24000,10,10)
    def until(end):
        nonlocal curr
        for v in range(len(path)):
            z=states[v]
            for t in range(curr,end):
                ab=path[v][t]if t<len(path[v])else controllers[v].pair(decode(k,z,t))
                z,r=step(k,z,*ab);count[v]+=r
            states[v]=z
        curr=end
    req=start(k)+17
    for i,settings in enumerate(module.programs(k)):
        timings=[];time0=time.process_time()
        rounds=module.period(settings)
        for stage in range(rounds):
            timer=time.process_time()
            net=module.schedule(k,i)
            module.advance(net,stage,rounds)
            timings.append(round(time.process_time()-timer,4))
        req+=rounds
        until(req)
        c=time.process_time()
        gain=0
        if net.ready:
            for v,z in enumerate(states):
                old=path[v][req:]
                new=net.improve(z,old,400-req,opt)
                if new is not old:
                    path[v]=path[v][:req]+new
                    taken[v]=min(taken[v],req)
                    gain+=1
        timings[-1]+=round(time.process_time()-c,4)
        episodes.append(dict(name=settings[0],geom=pretty(k,settings[1]),states=len(net.states),links=len(net.links),ready=net.ready,improved=gain,req=req,times=timings,cpu=sum(timings),peak=max(timings)))
        del net
        module.schedule.cache_clear();power()
    until(400)
    gc.set_threshold(*before)
    assert all(a>=b for a,b in zip(count,original)),(j,original,count)
    cpu=round(sum(v['cpu']for v in episodes),3);peak=round(max([v['peak']for v in episodes]+[0]),3)
    print(j,row['f'],sum(original)/16,sum(count)/16,'gain',sum(count)-sum(original),'cpu',cpu,'peak',peak,'mem',mem()[2],'passes',[(v['name'],v['states']//1000,v['improved'],v['ready'])for v in episodes],flush=True)
    return dict(j=j,f=row['f'],score=count,old=original,delta=[v-u for u,v in zip(original,count)],cpu=cpu,peak=peak,first=taken,passes=episodes,mem=mem())
def main(m,low,high,ids=()):
    module=importlib.import_module(m)
    dst=WORK/f'{m}_{low}_{high}.json'
    data=json.loads(dst.read_text()) if dst.exists() else {}
    with np.load(BASE/'model.npz')as model:base=dict(model)
    for j in ids or range(low,high):
        if j%5==4 or str(j)in data:continue
        clear();power()
        data[str(j)]=run_one(j,base,module);dst.write_text(json.dumps(data))
if __name__=='__main__':
 m,lo,hi,*ids=sys.argv[1:]
 main(m,int(lo),int(hi),list(map(int,ids)))



