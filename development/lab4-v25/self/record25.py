"""Collect exact V24-R development prefixes by invoking the joint controller once."""
from setup25 import *
from core import choose
import cadence24
from cadence24 import Team
import transfer8
from collections import Counter
from screen25 import F
import hashlib
generate=generator()

def sample(j,base,strict=False):
    power()
    m=22000091+1009*j
    ss=[22090201+1297*j+29*v for v in range(16)]
    assert 22000000<=min(*ss,m) and max(*ss,m)<22800000
    f=F[j%5];spec=generate(f,m)
    obs=[initial(spec,s)for s in ss]
    for o in obs[1::2]:o['players'].reverse()
    k=kitchen(obs[0])
    opt=choose(k.vector,base)
    zs=[encode(k,o)for o in obs]
    initial_z=zs[:]
    ctrls=[Team(opt) for _ in ss]
    A=np.zeros((400,16),np.uint8)
    times=[[] for _ in ss]
    raw=[]
    cpu=[];memory=[]
    before=gc.get_threshold()
    gc.set_threshold(24000,10,10)
    for t in range(400):
        c=time.process_time()
        if t==13:cadence24.layout.cache_clear()
        if t==21:cadence24.second_layout.cache_clear()
        for i,ctrl in enumerate(ctrls):
            z=zs[i]
            if t==0:current=obs[i]
            elif t>24 and hasattr(ctrl,'actions') and t<len(ctrl.actions):current={'step':t}
            else:current=decode(k,z,t)
            x,y=ctrl.pair(current)
            A[t,i]=6*x+y
            z,r=step(k,z,x,y)
            times[i].extend([t+1]*r)
            zs[i]=z
        if t==20:raw=[bytes(6*x+y for x,y in ctrl.actions)for ctrl in ctrls]
        cpu.append(time.process_time()-c)
        if t<32:
            memory.append(mem()[2])
            if strict:print(t,round(cpu[-1],2),mem(),flush=True)
            if mem()[2]>1140:raise RuntimeError(('memory threshold',j,t,mem()))
    gc.set_threshold(*before)
    digest=hashlib.sha256(A.tobytes()).hexdigest()
    score=list(map(len,times))
    reference=dict(score=score,orders=times,digest=digest,total=sum(cpu),peak=max(cpu),cpu=cpu[:30])
    summary=dict(f=f,m=m,j=j,seeds=ss,initial=initial_z,base=reference,new=reference,gain=[0]*16,first=[400]*16,mem=mem(),sample='joint')
    payload=np.stack([np.frombuffer(v[:400].ljust(400,b'\x1c'),np.uint8)for v in raw])
    lengths=np.array([min(400,len(v))for v in raw],np.int16)
    print('profile',j,f,sum(score)/16,round(max(cpu),3),round(sum(cpu),2),max(memory),flush=True)
    return summary,A,payload,lengths

if __name__=='__main__':
    begin,stop,*other=sys.argv[1:]
    with np.load(BASE/'model.npz')as model:base=dict(model)
    dst=WORK/'chef25_dev.json'
    for j in range(int(begin),int(stop)):
        meta=json.loads(dst.read_text())
        if 'onlybridge' in other and j%5!=4:continue
        if 'onlymain' in other and j%5==4:continue
        if 'verify' not in other and str(j) in meta['cases']:continue
        clear();power()
        row,A,raw,lengths=sample(j,base,'verbose'in other)
        if str(j)in meta['cases']:
            prior=meta['cases'][str(j)]['base']
            assert prior['score']==row['base']['score'] and prior['digest']==row['base']['digest']
            print('verified',j,flush=True)
        else:
            meta['cases'][str(j)]=row
            dst.write_text(json.dumps(meta,indent=1))
            np.savez_compressed(WORK/'dev'/f'{j}.npz',a=A,b=A,raw=raw,lengths=lengths)

