from pub22 import *
import inspect, pair22, numpy as np
from coord import connect,load_library
def build():
    # Invert the player ordering used for same-tick counter handoffs.
    # The rest of the precedence constraints are invariant.
    src=inspect.getsource(pair22.retime).replace('peer > i','peer < i').replace('def retime','def flip')
    env={'step':step,'zip_longest':pair22.zip_longest}
    exec(src,env)
    flip=env['flip']
    with np.load(S/'extra10.npz',allow_pickle=False) as f:
        res=dict(f)
    rows=[]; reward=[];paths=[]
    for i,(start,b,p)in enumerate(a.bonus[board]):
        u=begin(start)
        q=flip(k,u,p)
        v=tuple((y,x)for x,y in q)
        r=replay((u[1],u[0],*u[2:]),v)
        hits=[j for j in range(1,len(r))if r[j][1]>r[j-1][1]]
        assert len(hits)==len(b) and hits[-1]==len(q)
        rows.append(res['poses0'][i][::-1])
        reward.append(hits+[999]*(36-len(hits)))
        paths.append([6*x+y for x,y in v]+[28]*(400-len(v)))
    for name,x in (('poses0',rows),('orders0',reward),('move0',paths)):
        res[name]=np.concatenate([res[name],np.array(x,dtype=res[name].dtype)])
    np.savez_compressed(D/'discard-flipped.npz',**res)
def compare():
    new=load_library(D/'discard-flipped.npz')[board]
    old=a.bonus[board]
    print([row[:2] for row in new])
    cnt=Counter();beginning=Counter()
    for x in sorted(k.floor):
        for y in sorted(k.floor):
            if x==y:continue
            z=(4*x,4*y,1,1,(23,23),())
            p=connect(k,z,a.library[board])
            v=submission.routes10.improve(k,z,p,old)
            w=submission.routes10.improve(k,z,p,new)
            a0=replay(z,v[:400])[-1][1];a1=replay(z,w[:400])[-1][1]
            assert a1>=a0
            cnt[a0,a1]+=1
            if a1>a0:beginning[v[0]==w[0]]+=1
    print('all starts',cnt,beginning)
    (D/'known.json').write_text(json.dumps({'rows':[[x,y,n] for (x,y),n in cnt.items()],'same_opening':beginning[True]}))
if __name__=='__main__':
    build()
    compare()
