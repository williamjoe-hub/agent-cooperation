"""Offline self-only suffix replay. Unchanged V24-R prefixes are kept through t=20."""
from oracle25 import *
from core import choose,Controller
import course25 as module
import importlib

def process(j,base,mod=module,verbose=False):
    power();t0=time.perf_counter();c0=time.process_time()
    k,row,spec,A,B=development(j)
    if k.bridge:return dict(skip=True)
    opt=choose(k.vector,base)
    old=[tuple(divmod(a,6) for a in v)for v in A.T.tolist()]
    seen=[tuplez(z)for z in row['initial']]
    served=[0]*16
    backup=[Controller(opt,True,True,0)for _ in seen]
    waves=[]
    actual=np.zeros((400,16),np.uint8)
    score=row['base']['score']
    def advance(start,end):
        for v,(z,path)in enumerate(zip(seen,old)):
            for t in range(start,end):
                ab=path[t] if t<len(path)else backup[v].pair(decode(k,z,t))
                actual[t,v]=ab[0]*6+ab[1]
                z,n=step(k,z,*ab);served[v]+=n
            seen[v]=z
    current=0;peak=0
    for w,setting in enumerate(mod.propose(k)):
        if mem()[2]>900:raise RuntimeError(('memory',j,w,mem()))
        power()
        req=mod.start(k)+w*mod.PERIOD if hasattr(mod,'start')else mod.FIRST+(w+1)*mod.PERIOD-1
        advance(current,req)
        current=req
        if isinstance(setting[1],int) if len(setting)==2 else False:setting=setting[0]
        tag=','.join(code(c,''.join('ops'[h-1]for h in (1,2,3)if mask&(1<<h)),k)for c,mask in setting)
        cpu=[]
        for i in range(mod.FIRST+mod.PERIOD-1-req if not w else 0,mod.PERIOD):
            c=time.process_time()
            net=mod.workshop(k,w)
            mod.warm(net,i)
            cpu.append(time.process_time()-c)
        improved=0
        if net.ready:
            c=time.process_time()
            for v,z in enumerate(seen):
                prior=old[v][req:]
                if not prior:continue
                new=net.improve(z,prior,400-req,opt)
                if new is not prior:
                    old[v]=old[v][:req]+new
                    improved+=1
            cpu[-1]+=time.process_time()-c
        peak=max(peak,max(cpu))
        rec=dict(layout=tag,n=len(net.states),edges=len(net.links),success=net.ready,wave=w,time=sum(cpu),timings=cpu,improved=improved)
        waves.append(rec)
        if verbose:print(j,w,tag,'states',len(net.states),'gain',improved,'cpu',round(sum(cpu),2),'peak',round(max(cpu),2),'mem',mem(),flush=True)
        del net
        mod.workshop.cache_clear()
    advance(current,400)
    plot=WORK/mod.__name__;plot.mkdir(exist_ok=True)
    np.savez_compressed(plot/f"{j}.npz",a=actual)
    delta=[v-u for u,v in zip(score,served)]
    assert min(delta)>=0,(j,score,served)
    rec=dict(j=j,base=score,score=served,delta=delta,waves=waves,elapsed=round(time.perf_counter()-t0,3),cpu=round(time.process_time()-c0,3),peak=peak,mem=mem())
    print('summary',j,row['f'],'delta',sum(delta),'entries',[r['improved']for r in waves],'fail',sum(not v['success']for v in waves),'CPU',rec['cpu'],'peak',round(peak,2),'elapsed',rec['elapsed'],'mem',mem(),flush=True)
    return rec

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mod')
    parser.add_argument('output')
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stop',type=int,default=25)
    parser.add_argument('--which',default='')
    parser.add_argument('--verbose',action='store_true')
    opt=parser.parse_args()
    mod=importlib.import_module(opt.mod)
    dst=WORK/(opt.output+'.json')
    data=json.loads(dst.read_text())if dst.exists()else {}
    with np.load(BASE/'model.npz') as model:base=dict(model)
    indices=range(opt.start,opt.stop) if not opt.which else [int(x)for x in opt.which.split(',')]
    for j in indices:
        if str(j)in data or j%5==4:continue
        clear()
        v=process(j,base,mod,opt.verbose)
        data[str(j)]=v
        dst.write_text(json.dumps(data))




