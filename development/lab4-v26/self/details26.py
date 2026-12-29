from wake26 import *
from cruise26 import programs
def report(j):
 k,row,spec,a=dataset(j)
 labels=names(k)
 b=k.onions+k.plates+k.pots+k.goals
 d=[sum(x==1 for x in k.dist[c].values()) for c in b]
 l=[sorted(k.link[c,p] for p in k.pots) for c in (k.onions[0],k.plates[0],k.goals[0])]
 plan=[(v[0],v[2]//1000)for v in programs(k)]
 print(j,row['f'][:3],sum(d),''.join(map(str,d)),*l,*[pretty(k,labels[f])for f in ('pair_oos','pair_ops','reachp','oops')],plan)
for v in map(int,sys.argv[1:]):report(v)

