"""Paired prefix logs from joint V25 and later alternatives."""
from setup26 import *
from core import choose
from collections import Counter
import importlib,hashlib
F=('multiroom','bottleneck','open','ring','handoff')
generate=generator()

def scene(j):
    m=29000091+1009*j+(130231 if j>=100 else 0)
    ss=[29090201+1297*j+29*v+(199997 if j>=100 else 0) for v in range(16)]
    assert 29000000<=min(*ss,m) and max(*ss,m)<30000000
    return F[j%5],m,ss

def sample(j,base,Team,strict=False):
    power()
    f,m,ss=scene(j)
    spec=generate(f,m)
    obs=[initial(spec,s)for s in ss]
    for o in obs[1::2]:o['players'].reverse()
    k=kitchen(obs[0])
    opt=choose(k.vector,base)
    zs=[encode(k,o)for o in obs]
    initial_z=zs[:]
    ctrls=[Team(opt) for _ in ss]
    A=np.zeros((400,16),np.uint8)
    times=[[] for _ in ss]
    cpu=[];memory=[]
    before=gc.get_threshold()
    gc.set_threshold(24000,10,10)
    for t in range(400):
        c=time.process_time()
        for i,ctrl in enumerate(ctrls):
            z=zs[i]
            current=obs[i] if t==0 else decode(k,z,t)
            x,y=ctrl.pair(current)
            A[t,i]=6*x+y
            z,r=step(k,z,x,y)
            times[i].extend([t+1]*r)
            zs[i]=z
        if t in (12,20,28,36):
            raw=[bytes(6*x+y for x,y in ctrl.actions)if hasattr(ctrl,'actions')else b''for ctrl in ctrls]
            lens=np.asarray(list(map(len,raw)),np.int16)
            prefix=np.stack([np.frombuffer(v[:400].ljust(400,b'\x1c'),np.uint8)for v in raw])
            np.savez_compressed(dest/f'{j}_{t}.npz',a=prefix,lengths=lens)
        cpu.append(time.process_time()-c)
        if t<65:
            memory.append(mem()[2])
            if strict:print(t,round(cpu[-1],2),mem(),flush=True)
            if mem()[2]>1090:raise RuntimeError(('memory threshold',j,t,mem()))
    gc.set_threshold(*before)
    digest=hashlib.sha256(A.tobytes()).hexdigest()
    score=list(map(len,times))
    reference=dict(score=score,orders=times,digest=digest,total=sum(cpu),peak=max(cpu),cpu=cpu[:72])
    summary=dict(f=f,m=m,j=j,seeds=ss,initial=initial_z,base=reference,mem=mem(),sample='joint')
    print('profile',j,f,sum(score)/16,round(max(cpu),3),round(sum(cpu),2),max(memory),flush=True)
    return summary,A

if __name__=='__main__':
    begin,stop,*other=sys.argv[1:]
    team=next((a.split('=')[1]for a in other if a.startswith('team=')),'slope25')
    team=importlib.import_module(team).Team
    dest=WORK/next((a.split('=')[1]for a in other if a.startswith('dest=')),'dev')
    dest.mkdir(exist_ok=True)
    with np.load(BASE/'model.npz')as model:base=dict(model)
    for j in range(int(begin),int(stop)):
        if 'onlybridge' in other and j%5!=4:continue
        if 'onlymain' in other and j%5==4:continue
        if (dest/f'{j}.json').exists() and 'verify' not in other:continue
        clear();power()
        row,A=sample(j,base,team,'verbose'in other)
        (dest/f'{j}.json').write_text(json.dumps(row,indent=1))
        np.savez_compressed(dest/f'{j}.npz',a=A)

