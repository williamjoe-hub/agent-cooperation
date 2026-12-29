from helpaudit27 import *
from types import SimpleNamespace
import bench27
def evaluate(study,tag,delay,offset=0,mod=1,start='base',guard=4380):
    pool=analyze(study,start,delay)
    roster={int(m):list(f)for m,f in pool.items()}
    seed,n={'chalk':(7525821,8),'fielddev':(2751827,4),'landdev':(13861733,4)}[study]
    bench27.names=lambda s,m:{'affected':roster[m]}
    a=SimpleNamespace(study=study,maps=list(roster),tag=tag,seed=seed,n=n,light=True,guard=guard,groups=['affected'],mod=mod,offset=offset)
    bench27.run(a)
if __name__=='__main__':
    evaluate(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
