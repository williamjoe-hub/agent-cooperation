from verify25 import *
from trace25 import trace
def report(i):
    k,_=public(i)
    Q,A,R=read(i);seen=set();counter=Counter()
    buckets={}
    for n,((a,b),route,row)in enumerate(zip(Q.tolist(),A,R)):
        digest=route[12:].tobytes()
        if digest in seen: continue
        seen.add(digest)
        count=int((row<=400).sum())
        z=a,b,1,1,(23,)*len(k.pots),()
        used=set()
        dishes=0;onions=0;total=0
        for move in route:
            z,d=step(k,z,*divmod(int(move),6))
            used.update(z[5])
            dishes=max(dishes,(z[2]==5)+(z[3]==5)+sum(h==5 for c,h in z[5]))
            onions=max(onions,(z[2]==3)+(z[3]==3)+sum(h==3 for c,h in z[5]))
            total=max(total,len(z[5]))
        def tr(c,h):
            return f'{c%k.w}{c//k.w}{dict(zip((3,5,9),"ops"))[h]}'
        profile=count,tuple(sorted(tr(*pair)for pair in used)),dishes,onions,total
        counter[profile]+=1
        buckets[profile]=n
    for profile,n in counter.most_common(12):print(i,n,'row',buckets[profile],profile)
if __name__=='__main__':
    for i in sys.argv[1:]:report(int(i))

