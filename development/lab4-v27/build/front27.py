"""Find productive schedules in the observable greedy model, then verify each primitive action."""
from railsolve27 import *
from weather25 import predict
from dynamics import step
def run(a):
    spec=public()[a.m];k=kitchen(initial(spec,1))
    root=rail/'routes';root.mkdir(exist_ok=True)
    guard(a.guard)
    for var in a.var:
        for color in a.style:
            q=root/f'{a.m}-{color}-{var}-{a.spawn}-{a.role}-{a.side}-{a.width}-{a.items}-{a.flags}-{a.duration}'
            stub=str(q.relative_to(ROOT))
            name=q.with_suffix('.json')
            cmd=['build/rail/front27.exe',stub,a.width,color,var,a.spawn,a.items,a.flags,a.role,a.duration,a.side]
            if name.exists():result=read(name)
            else:
                if available()<a.guard-800:guard(a.guard-300)
                z=subprocess.run(list(map(str,cmd)),input=board(a.m),stdout=subprocess.PIPE,check=True,cwd=ROOT)
                stats,detail=z.stdout.decode('ascii').strip().splitlines()
                x,y,actions=detail.split()
                env=(int(x),int(y),1,1,(23,)*len(k.pots),())
                if a.role:env=(int(y),int(x),*env[2:])
                orders=unmatched=0
                for t in range(len(actions)//2):
                    u,v=map(int,actions[2*t:2*t+2])
                    expected=predict(k,env,1-a.role,color)
                    if expected!=v:unmatched+=1
                    env,r=step(k,env,*((v,u)if a.role else(u,v)))
                    orders+=r
                assert orders==int(stats.split()[1]),(orders,stats)
                result=dict(cmd=cmd,orders=orders,t=len(actions)//2,unmatched=unmatched,profile=stats,initial=[int(x),int(y)],path=actions,
                    cpp=sha(rail/'front27.cpp'),demo=sha(q.with_suffix('.demo')))
                save(name,result)
            print(q.stem,result['profile'],'drift',result['unmatched'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('m',type=int)
    p.add_argument('--style',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--var',type=int,nargs='+',default=[0,7,262])
    for k,d in dict(width=4800,spawn=65,items=2,flags=3,role=0,side=0,duration=400,guard=4390).items():p.add_argument('--'+k,type=int,default=d)
    run(p.parse_args())
