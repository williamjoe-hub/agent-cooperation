"""Replay a paired developmental game under a chosen frozen archive."""
from lab24 import *
import argparse
def episode(version,m,name,i,j,record=True,quiet=False):
    src=R/'base'if version=='base'else R/('src'if version=='src'else 'candidates/'+version+'/src')
    sys.path.insert(0,str(src))
    from submission import Agent
    from dynamics import initial,decode,step,encode
    from core import kitchen
    spec=public()[m]
    if name.startswith(('scratch','wide','serve','supply')):
        from scratchbench24 import Actor
        d=read(D/'scratchtest/base'/f'{m}_{name}.json')
        seed=d['seed']+7919*j+791*m
        b=Actor(m,name,[seed+2-i],1-i)
    else:
        folder='outside' if (D/'records/outside'/f'{m}_{name}.json').exists() else 'base'
        path=D/'records'/folder/f'{m}_{name}.json'
        d=read(path if path.is_file()else D/'pressure'/'base'/f'{m}_{name}.json')
        seed=d['seed']+10739*j+767*m
        b=opponent(name,m,[seed+2-i],1-i)
    o=initial(spec,seed)
    if j&1:o['players'].reverse()
    init=o
    a=Agent(src);a.reset([seed+1+i],i)
    k=kitchen(o)
    z=encode(k,o)
    def desc(p,h):
        return f'{p//4%k.w}{p//4//k.w}'+'^v><'[p%4]+'-obs'[[1,3,5,9].index(h)]
    trace=[];score=0;last=-100
    for t in range(400):
        u=a.act_batch([o])[0];v=b.act_batch([o])[0]
        x=(v,u)if i else (u,v)
        y,r=step(k,z,*x)
        e=a.sessions[0];st=getattr(e,'record24',None)
        route=getattr(st,'last',None)
        cur=dict(t=t,z=z,x=x,r=r,branch=route)
        if st is not None:cur.update(margin=st.stat.features(),rates=[st.fed,st.cups,st.held,st.sold],prior=list(getattr(e.track24,'dist',[])),posterior=list(getattr(e.track24,'skill',[])),delay=e.track24.win-t)
        trace.append(cur)
        if not quiet and (r or z[2:4]!=y[2:4] or t-last>=12):
            last=t
            print(t,desc(z[i],z[i+2]),desc(z[i^1],z[3-i]),z[4],z[5],u,v,route,round(cur.get('margin',[0.])[-1],2),score,flush=True)
        score+=r
        o=decode(k,y,t+1);z=y
    if record:save(D/'cases'/f'{version}_{m}_{name}_{i}_{j}.json',dict(name=name,m=m,version=version,role=i,j=j,start=init,seed=seed,score=score,trace=trace))
    print('end',score,'base',d['orders'][i][j])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('version');p.add_argument('m',type=int);p.add_argument('peer')
    p.add_argument('i',type=int);p.add_argument('j',type=int)
    a=p.parse_args()
    episode(a.version,a.m,a.peer,a.i,a.j)

