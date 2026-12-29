from pathlib import Path
import pickle,zlib
from collections import Counter,defaultdict
def dataset(tag):
    for p in sorted((Path('samples')/tag).glob('*.dat')):
        d=pickle.loads(zlib.decompress(p.read_bytes()))
        yield d
def metrics(tr,i,w):
    stats=Counter()
    for r,s in zip(tr,tr[1:]):
        for p,k in [(i,'m'),(1-i,'h')]:
            x,y=r[p+2],s[p+2]
            if x==y:
                if r[p]//4==s[p]//4:stats[k+'wait']+=1
                continue
            f=r[p]//4+(-w,w,1,-1)[r[p]%4]
            if (x,y)==(1,3):stats[k+'onion']+=1
            if (x,y)==(1,5):stats[k+'plate']+=1
            if (x,y)==(3,1)and all(f!=c for c,v in s[5]):stats[k+'fill']+=1;stats[k+str(f)]+=1
            if (x,y)==(5,9):stats[k+'take']+=1
            if (x,y)==(9,1)and all(f!=c for c,v in s[5]):stats[k+'goal']+=1
            if (x,y)in ((9,1),(3,1),(5,1))and any(f==c for c,v in s[5]):stats[k+'dump']+=1
            if (x,y)in ((1,9),(1,3),(1,5))and any(f==c for c,v in r[5]):stats[k+'get']+=1
    return stats
def tab(tag='v25',filt=lambda d:True):
    rows=defaultdict(list)
    for d in dataset(tag):
        if filt(d):rows[d['j']].append(d)
    for j,a in sorted(rows.items()):
        s=a[0]['layout']['grid'];w=len(s[0]);pots=[c for c,v in enumerate(''.join(s))if v=='P']
        print(j,'/'.join(s).replace(' ','.'))
        for d in a:
            ts=d['traces'];cnt=sum([metrics(tr,v//d['n'],w)for v,tr in enumerate(ts)],Counter())
            def fmt(k):
                return ' '.join(str(round(cnt[k+t]/len(ts)))for t in [str(p)for p in pots]+['goal','dump','get','wait'])
            print(f"{d['who']:>9} {sum(d['scores'])/len(ts):>5.2f}",fmt('m'),'|', fmt('h'))
if __name__=='__main__':
    import sys
    tab(*sys.argv[1:])
