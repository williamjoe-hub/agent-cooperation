from make import *
import collections,itertools
sys.path.insert(0,str(R/'base'))
import coord,dynamics,core,routes10,sync12
def libraries():
    return [coord.load_library(R/'base'/(name+'.npz'))for name in ('skills','extra10','cycle12')]
def inspect(m,libs,full=True):
    o=dynamics.initial(M[m],0)
    k=core.kitchen(o)
    g=tuple(map(tuple,o['objects']))
    goals,bonus,cycle=[lib.get(g,())for lib in libs]
    stats=collections.Counter()
    if M[m]['source']=='generated':
        pairs=itertools.permutations(sorted(k.floor),2)
        if m==8:pairs=[(s,t)for s,t in pairs if s%k.w<=3 and t%k.w>=5]
    else:pairs=[tuple(x+y*k.w for x,y in M[m]['starts'])]
    fail=[]
    for s,t in pairs:
        z=(4*s,4*t,1,1,(23,)*len(k.pots),())
        a=coord.connect(k,z,goals)
        if bonus:a=routes10.improve(k,z,a,bonus)
        if cycle:a=sync12.improve(k,z,a,cycle)
        ct=[];v=z
        for i,(x,y)in enumerate(a[:400],1):
            v,d=dynamics.step(k,v,x,y)
            ct.extend([i]*d)
        stats[len(ct)]+=1
        if len(ct)<[14,18,18,26,16,12,16,14,11,13][m]:fail.append((s,t))
    print(m,stats,len(fail),fail[:20],flush=True)
if __name__=='__main__':
    libs=libraries()
    for m in map(int,sys.argv[1:]):inspect(m,libs)
