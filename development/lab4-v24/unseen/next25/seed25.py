if __name__=='__main__':
    import resource25
    resource25.wait()
"""Generate additional development or held-out samples with the verified response index."""
from paired25 import *
import express25
from safebench25 import clean,destination
ORIGIN=bench.install
def setup(var):
    ORIGIN(var)
    normal=bench.Episode.act
    def dispatch(e,obs):
        if not e.active and e.response.unseen and not e.k.bridge:express25.enable(e)
        return normal(e,obs)
    bench.Episode.act=dispatch
def execute(selected,pools,n,variants):
    bench.install=setup
    bench.trial=destination
    os.environ.pop('FAST',None)
    os.environ.pop('SCREEN',None)
    model=bench.agent()
    begin=time.perf_counter()
    for j in ranges(selected):
        for group in pools.split(','):
            name=name_for(j,group)
            for var in variants.split(','):
                d=bench.run(model,j,name,n,var)
                print(j,FAMS[j%4],name,var,d['scores'],round(d['cost'],3),round(d['peak'],3),mem(),round(time.perf_counter()-begin,2),flush=True)
                if mem()[-1]>475 or free_virtual()<1500:clean()
        clean()
if __name__=='__main__':execute(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4])

