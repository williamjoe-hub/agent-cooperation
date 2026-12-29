"""Find hard unseen geometries with a single point of access to an essential station."""
from dev21 import *
from shift21 import aisles
def indices(begin,end):
    for seed in range(begin,end):
        spec=generate('multiroom',seed);k=kitchen(initial(spec,0))
        offsets=(-k.w,k.w,1,-1)
        for mouth,cells,sites in aisles(k):
            for p in sites:
                if all(p+d in cells or p+d not in k.floor for d in offsets):
                    yield (4*(seed-3206100),seed,p,len(cells))
                    break
if __name__=='__main__':
    for q,s,p,n in indices(3206270,3206750):
        print(q,s,p,n)

