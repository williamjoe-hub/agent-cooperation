"""For every stored trajectory, check the official rule outputs on those observations."""
from bench import *
def verify(paths):
    total=errors=0
    details=[]
    for path in paths:
        d=read(path);m=d['m'];n=d['n'];j=d['j'];name=d['name']
        k=core.kitchen(initial(m,0))
        for v,tr in enumerate(d['traces']):
            i=v//n
            seed=9035707+299932*j+1999*(v%n)+2-i
            rng=np.random.default_rng(seed)
            rng2=np.random.default_rng(seed)
            for t,row in enumerate(tr):
                z=row[:6]
                obs=decode(k,z,t)
                a=policy_lib.greedy(obs,1-i,rng,name)
                b=fast_greedy(k,z,1-i,name,rng2)
                total+=1
                if a!=row[7] or b!=row[7]:
                    errors+=1
                    if len(details)<8:details.append((path.name,v,t,z,a,b,row[7]))
        if mem()[-1]>250:purge()
    print('paths',len(paths),'steps',total,'mismatches',errors,'examples',details)
    return errors
if __name__=='__main__':
    paths=[p for p in DATA.glob(sys.argv[1]) if p.name.split('-')[1]in RULES]
    if verify(paths):raise SystemExit(1)
