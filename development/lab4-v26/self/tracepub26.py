from verify25 import *
def find(m,name,geo):
 data=json.loads((WORK/(name+'.json')).read_text())
 row=data[geo]
 k,_=public(m)
 p=Path(row['name'])
 q=outputs(p.name)
 band=tuple(map(int,(WORK/(p.name+'.in')).read_text().splitlines()[0].split()))
 inp=(WORK/(p.name+'.in')).read_text().splitlines()
 idx=min(range(len(q)),key=lambda i:q[i][2])
 a,b,*_=list(map(int,inp[idx-len(q)].split()))
 actor=[int(inp[1+c].split()[0])for c in (a,b)]
 return k,tuple(actor)+(1,1,(23,23),()),q[idx][4]
def trace(k,z,acts,detail=True):
 code={q:p for s,group in zip(['o','b','x','A','B'],[k.onions,k.plates,k.goals,k.pots[:1],k.pots[1:]]) for p in (s,) for q in group}
 fmt=lambda c:f'{c%k.w}{c//k.w}'
 stage=[[],[]];counts=Counter()
 for t,(x,y) in enumerate(acts,1):
    r,n=step(k,z,x,y)
    for i,a in enumerate((x,y)):
        if a!=5:continue
        s=z[i];c=s//4+(-k.w,k.w,1,-1)[s%4]
        desc=code.get(c)
        if desc is None:
            kind={3:'o',5:'p',9:'s'}[max(r[2+i],z[2+i])]
            op='+'if r[2+i]<z[2+i]else '-'
            desc=fmt(c)+kind+op
            counts[(desc,fmt(s//4))]+=1
        if desc=='x':counts[(desc,i)]+=1
        stage[i].append(f'{t}{desc}')
    z=r
 print(len(acts),'features',counts)
 if detail:print(*map(' '.join,stage),sep='\n')
if __name__=='__main__':
 for m,n,geo in [(6,'shelf6_24ops,34o','24ops,34o,56s'), (7,'pub7','43ops,45p,20o'), (4,'pub4','32o,42o,22o')]:
    k,z,path=find(m,n,geo)
    print(m,z)
    trace(k,z,path)

