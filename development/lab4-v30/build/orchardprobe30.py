"""Estimate the cost and attainable gain when the cooks have already taken N steps."""
from archbatch30 import *
from dynamics import step
from sparse26 import Flow
def run(cfg):
    budget(cfg.guard)
    for path in sorted((HOME/'search/archer/shallow').glob('*.json')):
        data=read(path)
        if not cfg.all and data['best']<=data['prior']:continue
        base=read(HOME/'studies/joint/dev/leansail2'/path.name)
        spec=terrain(data['m'])
        k,poses=observe(spec,data['seeds'])
        pairs=[tuple(map(lambda t:divmod(t,6),seq))for seq in base['routes']]
        values=[x for x in data['results']if x['status']==0]
        if not values:continue
        pick=min(values,key=lambda x:(-x['mean'],x['states']))
        entries=tuple(tuple(r)for r in pick['counters'])
        start=time.process_time()
        net=Flow(k,entries,2,2,23,2,0,cfg.cap)
        created=time.process_time()
        net.expand(cfg.cap)
        built=time.process_time()
        net.prepare();setup=time.process_time()
        net.solve(31)
        end=time.process_time()
        counts=[]
        assert net.ready
        for off in cfg.at:
            acc=0
            for j,((a,b),seq)in enumerate(zip(poses,pairs)):
                state=(a,b,1,1,(23,23),());value=len(base['events'][j])
                for y in seq[:off]:state,_=step(k,state,*y)
                new=net.find(state,seq[off:],400-off,value,limit=cfg.limit)
                if new:
                    assert len(new)+off<=400
                    total=0
                    for y in new:
                        state,u=step(k,state,*y);total+=u
                    assert total>value,(path.name,value,total)
                    acc+=total-value
            counts.append(acc)
        print(path.stem,data['kind'],data['prior'],data['best'],pick['states'],len(net.rank),
              'time',*(round(y-x,2)for x,y in zip([start,created,built,setup,start,end],[created,built,setup,end,end,time.process_time()])),
              counts,flush=True)
        del net
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--cap',type=int,default=240000);a.add_argument('--all',action='store_true')
    a.add_argument('--at',type=int,nargs='+',default=[0,2,4,6,8,12,20])
    a.add_argument('--limit',type=int,default=512);a.add_argument('--guard',type=int,default=2450)
    run(a.parse_args())

