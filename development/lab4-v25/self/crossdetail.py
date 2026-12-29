from cross25 import *
def runone(j,setting,limit=3,gap=4,cap=3400000):
    k,row,spec,a,b=development(j)
    r=run(j,setting,limit,gap,cap)
    if r.get('error'):return
    records=outputs('study/cross')
    info=move_book(k,shelves(setting))
    queries,refs,real,order=states(k,row,a,(0,2,12,20,27),info)
    counts=Counter()
    for (v,t),z,line in zip(refs,real,records):
        if t not in (0,20)or not line[-1]:continue
        q=lambda c:f'{c%k.w}{c//k.w}'
        seq=[[],[]];used=set();deliver=[]
        for u,(x,y)in enumerate(line[-1]):
            after,delta=step(k,z,x,y)
            if delta:deliver.append(t+u+1)
            for i,act in enumerate((x,y)):
                if act!=5:continue
                s=z[i]
                site=s//4+(-k.w,k.w,1,-1)[s%4]
                h=spec['grid'][site//k.w][site%k.w]
                inv='-ops'[H[z[2+i]]]
                if h=='W' and inv!='-':used.add((site,inv))
                seq[i].append((u+t+1,h+q(site),inv))
            z=after
        keys=tuple(sorted(q(s)+i for s,i in used))
        counts[t,keys]+=1
        if counts[t,keys]==1:
            print('example',v,t,keys,'orders',deliver)
            for a in seq:print(' '.join(f'{t}:{s}{i}'for t,s,i in a))
    print('counts',counts)
if __name__=='__main__':runone(int(sys.argv[1]),sys.argv[2])

