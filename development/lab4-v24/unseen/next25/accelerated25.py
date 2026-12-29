if __name__=='__main__':
    import resource25
    resource25.wait()
"""Run the verified candidate components with replay-reset and opening-cache release."""
from paired25 import *
from safebench25 import destination,clean
import lifetime25,rapid25,carriage25,express25
base_install=bench.install
base_init=bench.Episode.__init__
base_act=bench.Agent.act_batch
def install(var):
    base_install(var)
    original=bench.Episode.act
    def choose(e,o):
        if not e.active and e.response.unseen and not e.k.bridge:
            rapid25.enable(e)
            express25.enable(e)
            if var not in ('team','v22'):carriage25.enable(e)
        return original(e,o)
    bench.Episode.act=choose

def init(e,*a):
    base_init(e,*a)
    lifetime25.prepare(e)
def act(agent,obs):
    return lifetime25.call(base_act,agent,obs)
def run():
    selection,pools,n,variants=sys.argv[1:5]
    n=int(n)
    bench.install=install
    bench.trial=destination
    bench.Episode.__init__=init
    bench.Agent.act_batch=act
    os.environ.pop('FAST',None)
    os.environ.pop('SCREEN',None)
    agent=bench.agent()
    start=time.perf_counter()
    for j in ranges(selection):
        for pool in pools.split(','):
            if free_virtual()<2048:
                import resource25
                clean()
                resource25.wait()
            name=name_for(j,pool)
            for var in variants.split(','):
                d=bench.run(agent,j,name,n,var)
                print(j,name,var,d['scores'],round(d['cost'],3),round(d['peak'],3),mem(),round(time.perf_counter()-start,1),flush=True)
                if mem()[-1]>470:clean()
        clean()
if __name__=='__main__':run()


