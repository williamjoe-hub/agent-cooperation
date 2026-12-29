"""Survey terminal workstation access, with no rollout of any undeveloped map."""
from paired25 import *
from aisle25 import lanes
from work13 import area
def main():
    for j in ranges(sys.argv[1]):
        k=core.kitchen(initial(layout(j),0))
        if area(k)!=3:continue
        neighbors,steps,chains=lanes(k)
        print(j,*(k.onions+k.plates+k.goals+k.pots),flush=True)
        for chain,depth,dist,has_o in chains:
            gate=chain[-1]
            job=[]
            for label,c in zip('OBXPQ',k.onions+k.plates+k.goals+k.pots):
                active=[c+d for d in steps if c+d in k.floor]
                sparse=[depth[x]for x in active if x in depth and depth[x]>0]
                if not sparse:continue
                single=len(sparse)==len(active)
                job.append(f'{label}'+str(max(sparse))+('!'if single else'+'))
            print(' ',gate,chain[:-1],*job)
if __name__=='__main__':main()
