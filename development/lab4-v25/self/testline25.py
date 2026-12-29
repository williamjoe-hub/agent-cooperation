"""Replay selected anchors against the independent development simulator."""
from oracle25 import *
from line25 import Factory
def layout(k,s):
    return {y*k.w+x:sum(2<<(('ops'.index(h)))for h in v)for (x,y),v in shelves(s)}
def replay(j,g,cfg=(3,2,23,0),limit=650000,ticks=(0,12,20,27),engine=Factory,verbose=False):
    power()
    k,row,spec,a,b=development(j)
    score=row['new']['score']
    ts=[];tc=[]
    def check():
        ts.append(time.perf_counter());tc.append(time.process_time())
    def stamp():
        return ['%.2f'%(b-a)for a,b in zip(tc,tc[1:])]
    check()
    net=engine(k,layout(k,g),*cfg,cap=limit)
    check()
    while not net.closed:
        net.expand(48000)
        if verbose:print('expand',len(net.rank),len(net.states),len(net.links),mem(),round(time.process_time()-tc[1],3),flush=True)
    check()
    if net.failed:
        print('limit',j,g,len(net.states),len(net.links),stamp(),mem(),flush=True);return
    net.prepare();check()
    net.solve(31);check()
    if verbose:print('eta',net.solved,mem(),stamp(),flush=True)
    result={}
    for t in ticks:
        gained=0
        for i,z in enumerate(row['initial']):
            z=tuplez(z)
            count=0
            for u in range(t):
                z,n=step(k,z,*divmod(int(b[u,i]),6));count+=n
            prior=tuple(divmod(ab,6)for ab in b[t:,i].tolist())
            path=net.find(z,prior,400-t,score[i]-count)
            if not path:continue
            assert len(path)<=400-t
            for x,y in path:
                z,r=step(k,z,x,y);count+=r
            assert count>score[i],(i,t,len(path),count,score[i])
            gained+=count-score[i]
        result[t]=gained
    check()
    print('line',j,g,len(net.states),len(net.links),'gain',result,'time',stamp(),'wall',round(ts[-1]-ts[0],3),'memory',mem(),flush=True)
    return result,stamp(),len(net.states),len(net.links)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        j,geom=arg.split(':')
        replay(int(j),geom,verbose=True);clear()

