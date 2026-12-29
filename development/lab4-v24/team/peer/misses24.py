"""Diagnose closing-window delivery opportunities in the development split."""
from bench24 import *
from finish24 import trips
from collections import Counter,defaultdict

def opportunities(split='fit',ref='crossing24',n=2):
    report=Counter(); reasons=Counter(); pair=Counter(); age=Counter(); sure=Counter()
    for j,who in jobs(split):
        for name in who:
            p=file(j,name,n,ref,0)
            if not p.exists():continue
            data=load(p); k=kitchen(initial(data['map'],0))
            for ix,tr in enumerate(data['traces']):
                i=ix//n; g=group(name)
                possible=False;two=False;strict=False;where=0
                remaining=0
                for h in range(1,41):
                    row=tr[-h];z=row[:6]
                    remaining+=row[8]
                    if 9 not in row[2:4] and min(row[4])>20:continue
                    us=trips(k,z,i)
                    can={c:len(path) for c,path in us.items()if len(path)<=h}
                    if not can:continue
                    if remaining<1:
                        if not possible:
                            reasons[(z[i+2],z[3-i])]+=1
                            age[h//5]+=1
                            where=h
                        possible=True
                        safe=trips(k,z,i,z[1-i]//4)
                        if any(len(path)<=h for path in safe.values()):strict=True
                    if remaining<2:
                        them=trips(k,z,1-i)
                        if any((u!=v or u==-1)and len(p)<=h for u in can for v,p in them.items()):
                            two=True
                report[g]+=possible;pair[g]+=two;sure[g]+=strict
        purge(True)
    print('solo',report,'no tile conflict',sure,'joint',pair,'hands',reasons,'slack',age)
if __name__=='__main__':opportunities(*sys.argv[1:])

