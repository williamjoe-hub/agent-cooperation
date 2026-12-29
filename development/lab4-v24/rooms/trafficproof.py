"""Development diagnostic. Test how long a station can stay covered before new poses are tried."""
from quick import *
from collections import Counter
import oxygen,life

# Each configuration starts at a genuine floor pose and one of the only access tiles.
# Compare exploration while a synthetic cook repeatedly waits.
CONFIGS=(
    (10,(19,11),1,3,(23,23),()),
    (16,(15,25),9,1,(22,23),()),
    (52,(43,51),1,3,(0,0),()),
    (15,(16,24),5,5,(0,23),()),
)
def test(k,cell,approach,h,g,pots,items,mode):
    s=4*approach;b=4*cell
    states=oxygen.accessible(k,s,cell)
    feasible={x for x,_,_ in states}|{s}
    z=(s,b,h,g,pots,items)
    actor=life.Guard();last=4
    when={}
    for t in range(260):
        actor.watch(k,z,0,last)
        u=actor.plan(k,z,0,400-t,mode)
        if u is None:u=4
        when.setdefault(z[0],t)
        z,n=step(k,z,u,4)
        assert 0<=u<=5 and z[1]//4==cell
        last=u
    hit=[when.get(x,260)for x in feasible]
    return len(feasible),sum(t<=100 for t in hit),sum(t<260 for t in hit),np.mean(hit)

def main():
    k=kitchen(initial(public()[9],1))
    for mode in (60,1,6,11,16,26,36,57,301,326,764):
        scores=[]
        for c,entry,h,g,pots,it in CONFIGS:
            for p in entry:
                scores.append(test(k,c,p,h,g,pots,it,mode))
        print(mode,np.mean(scores,axis=0).round(2),flush=True)
if __name__=='__main__':main()
