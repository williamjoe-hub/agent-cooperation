from probeall26 import *
from port26 import Port
def inspect(net,at):
    o=Roller(9,'port26')
    k=kitchen(initial(public()[9],123));print('m9',public()[9]['grid'])
    stats,actions=o.test(net,at,20,1,True)
    summary=defaultdict(Counter)
    block=defaultdict(Counter)
    mixes=defaultdict(list)
    for id_,(g,v)in enumerate(zip(o.group,stats)):
        cohort='active' if g in ('warm','example','mate0','mate1')else 'raw' if g=='raw' else 'other'
        side,peer,_=o.ids[id_];side=int(side);peer=o.names[peer]
        if cohort=='active'and net.startswith('dock'):continue
        if cohort!='active'and not net.startswith('dock'):continue
        tr=o.tr[id_];s=tr[0]
        z=(int(s[side]),int(s[1-side]),1,1,(23,23),())
        a=Port(k,z,side);score=0
        high=Counter();low=Counter();occupy=Counter()
        for t,(u,r,n,target)in enumerate(actions[id_]):
            u=int(u);r=int(r)
            y,reward=step(k,z,*((r,u)if side else(u,r)))
            a.note(y,u,t+1)
            score+=reward
            assert score==int(n)
            cell=z[1-side]//4
            if a.empty>30:
                pair=(z[side]//4,z[side+2],z[1-side]//4,z[3-side+0],*z[4],z[5])
                low[pair]+=1
                occupy[cell]+=1
                high[(target,u)]+=1
            z=y
        summary[cohort][score]+=1
        mixes[peer].append([score,o.base[id_],a.total[1][0],a.total[1][2],a.total[1][3],a.total[1][4],v[3],v[4]])
        if score==0:
            print('zero',peer,side,id_,o.base[id_],v[3:].tolist(),a.total,low.most_common(2),occupy.most_common(3),flush=True)
        block[cohort].update(occupy)
    for g in summary:print('all',g,summary[g],block[g].most_common(9))
    for p in mixes:print('peer',p,np.round(np.mean(mixes[p],0),2))
if __name__=='__main__':
    guard(4200)
    inspect('dock',1350);inspect('clove',1500)
