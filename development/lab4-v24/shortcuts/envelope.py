from replay import *
from bundle import coverage
def upper(entries):
    k=env(7);cover=set()
    for f,a,b,len1,len2 in entries:
        left=[s for s,d in coord.distance(k,a).items()if d<=len1]
        right=[s for s,d in coord.distance(k,b).items()if d<=len2]
        cover|={(s,u)if not f else (u,s)for s in left for u in right if s//4!=u//4}
    return cover
def schedules():
    ret=[]
    for x in sorted(Path('.').glob('start7_*.txt')):
        n,end,f,e=readtrail(x)
        if n<15:continue
        _,_,a=e[0];t,_,b=next(q for q in e if q[1]==1)
        ret.append((f,a,b,400-end,t-1+400-end))
    return sorted(set(ret))
def norm(rows):
    return [e for e in rows if not any(f[:3]==e[:3]and f!=e and f[3]>=e[3]and f[4]>=e[4]for f in rows)]
if __name__=='__main__':
    k=env(7)
    rows=[unpacked(7,x)[0]for x in Path('plans7.txt').read_text().splitlines()]
    covered=set().union(*(coverage(k,row)for row in rows))
    sched=norm(schedules())
    print('frontier',sched)
    u=upper(sched)
    print('coverage',len(covered),'upper',len(u),'missed',len(u-covered),'extra',len(covered-u))
    print('missed',collections.Counter((s//4,t//4)for s,t in u-covered).most_common(40))
    for f in (0,1):
        for a,b in [(79,187),(187,79),(79,79),(187,187)]:
            sub=[e for e in sched if e[:3]==(f,a,b)]
            both=[e for e in sched if e[1:3]==(a,b)]
            fill=[(f,a,b,x,y)for _,_,_,x,y in both]
            print(f,a,b,len(upper(sub)),len(upper(fill)-covered))

