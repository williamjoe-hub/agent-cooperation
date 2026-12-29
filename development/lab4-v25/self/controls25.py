"""Directly replay every candidate prefix against local standard partners.

For each start, the old and proposed controllers remain identical until
their first different action. If the visible teammate deviates before this
step, both controllers drop to the unchanged mixed policy on the same tick.
"""
from oracle25 import *
from policy_lib import greedy
class Clean:
    def random(self):return 1.0

def inspect(j,module,samples=2):
    k,row,spec,A,B=development(j)
    path=WORK/module/f'{j}.npz'
    if not path.is_file():return []
    with np.load(path)as f:new=f['a'].copy()
    result=[]
    for v,start in enumerate(row['initial']):
        differences=np.flatnonzero(A[:,v]!=new[:,v])
        if not len(differences):continue
        t=int(differences[0])
        states=[tuplez(start)];obs=[]
        for u in range(t):
            obs.append(decode(k,states[-1],u))
            states.append(step(k,states[-1],*divmod(int(A[u,v]),6))[0])
        for role in (0,1):
            for name in ('balanced','patient','delivery'):
                for i in range(samples):
                    seed=22110103+j*2909+v*179+role*43+9*i
                    assert 22000000<=seed<22800000
                    rng=Clean()if not i else np.random.default_rng(seed)
                    when=t
                    for u in range(t):
                        partner=greedy(obs[u],1-role,rng,name)
                        pair=list(divmod(int(A[u,v]),6))
                        pair[1-role]=partner
                        if step(k,states[u],*pair)[0]!=states[u+1]:
                            when=u+1
                            break
                    else:when=999
                    result.append((j,v,role,name,seed if i else None,t,when))
    return result

if __name__=='__main__':
    label=sys.argv[1]
    dst=WORK/(label+'_mixed.json')
    allrows=[]
    for j in range(int(sys.argv[2])):
        power()
        if j%5==4:continue
        rows=inspect(j,label)
        if not rows:continue
        print('check',j,len(rows),'earliest',min(r[-2] for r in rows),'last',max(r[-1]for r in rows),'risk',sum(r[-1]==999 for r in rows),flush=True)
        allrows.extend(rows)
        dst.write_text(json.dumps(allrows))
    print('exposed',len(allrows),'same until change',[r for r in allrows if r[-1]==999][:20])

