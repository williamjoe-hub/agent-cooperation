"""Classify prolonged intervals of unchanged stove load on unmodified baseline runs."""
from failure24 import *
from collections import Counter
def why(i,tr,w,old=False):
    blocked=free=0
    m=Counter()
    for t,z in enumerate(tr):
        if t==0:continue
        prev=tr[t-1]
        free=free+1 if z[4]==prev[4] else 0
        s,q=z[i]//4,z[1-i]//4
        a,b=(z[6+i],z[7-i]) if old else (z[6],z[7])
        da=s+(-w,w,1,-1,0,0)[a]
        db=q+(-w,w,1,-1,0,0)[b]
        if a<4 and b<4 and da==db:k='converge'
        elif a<4 and b<4 and da==q and db==s:k='headon'
        elif da==q:k='against'
        elif db==s:k='blocking'
        elif a==4:k='wait'
        elif a==5:k='interact'
        else:k='other'
        if free>=13:
            m[k]+=1
    return m
def diagnose(data,old=False):
    table={}
    for fam,who,j,i,score,tr,m in data:
        key=fam,'rule' if who in ('balanced','patient','delivery') else 'map' if who in ('fixed','adjusted') else 'gen'
        cnt=table.setdefault(key,Counter())
        cnt.update(why(i,tr,len(m['grid'][0]),old))
        cnt['n']+=1
    for k,c in sorted(table.items()):
        n=c.pop('n')
        print(*k,n,round(sum(c.values())/n,2),' '.join(f'{name}={v/n:.1f}'for name,v in c.most_common()))
if __name__=='__main__':
    x=sys.argv[1]
    diagnose(old(x)if '-' not in x else new(x),'-' not in x)

