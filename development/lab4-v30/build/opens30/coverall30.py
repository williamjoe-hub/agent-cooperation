from meta30 import *
import sync12
def choices(m,k):
    if m<5:
        (x,y),(u,v)=PUBLIC[m]['starts']
        return itertools.product(range((y*k.w+x)*4,(y*k.w+x)*4+4),range((v*k.w+u)*4,(v*k.w+u)*4+4))
    if m==8:
        return itertools.product([p for p in k.moves if p//4%k.w<4],[p for p in k.moves if p//4%k.w>4])
    return ((s,t)for s,t in itertools.permutations(k.moves,2) if s//4!=t//4)
def exact(m,pool):
    k,board=spec(m);slots=[p.get(board,())for p in pool]
    counts=collections.Counter();wn=[]
    goals={0:14,1:18,2:18,3:27,4:16,5:12,6:16,7:14,8:11,9:13};goal=goals[m]
    # Check every legal start. Most are certified by a direct route to a full-count plan.
    feasible=[]
    for lib in slots:
        feasible.append(sorted([(o[goal-1],t,(distance(k,t[0]),distance(k,t[1])))for t,o,p in lib if len(o)>=goal]))
    for s,t in choices(m,k):
        z=(s,t,1,1,(23,)*len(k.pots),())
        success=False
        if m==6:
            q=connect(k,z,slots[0])
            q2=sync12.improve(k,z,q,slots[2])
            success=bool(q2) and q2 is not q and len(q2)<=400
        else:
            for lib in feasible:
                if not lib:continue
                for t0,tar,(left,right) in lib:
                    if t0+max(left.get(s,900),right.get(t,900))>400:continue
                    if route(k,(s,t),tar,min(400-t0,max(left[s],right[t])+4)) is not None:
                        success=True;break
                if success:break
        counts[success]+=1
        if not success:wn.append((s,t))
    print('m',m,'goal',goal,'counts',counts,'misses',wn[:6],flush=True)
if __name__=='__main__':
    pools=[load_library(SRC/(p+'.npz')) for p in ('skills','extra10','cycle12','shortcuts24','anchors29')]
    for m in [int(a)for a in sys.argv[1:]]:exact(m,pools)
