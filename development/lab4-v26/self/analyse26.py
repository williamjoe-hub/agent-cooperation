"""Estimate the menu of sparse continuations by replayed start-specific headroom."""
from compact26 import *
from thin26 import *
def labels(k):
    groups={}
    def add(entries,name):
        x=pretty(k,entries)
        groups.setdefault(x,[]).append(name)
    for q,n in fresh(k).items():add(q,n)
    for n,q in proposals(k).items():add(q,n)
    for n,q in collection(k).items():add(q,n)
    for q,n in lines(k).items():add(q,n)
    return groups
def readfiles(files):
    rows=defaultdict(list)
    count=Counter()
    for f in files:
        d=json.loads((WORK/(f+'.json')).read_text())
        for key,q in d.items():
            if 'delta' not in q:continue
            j=q['j'];count[j]+=1
            rows[j].append((q['geom'],q['states']//1000,q['delta']))
    return rows,count
def bestat(v,t):
    k=min(v,key=lambda x:abs(int(x)-t))
    return sum(v[k])
def scan(where=None,solo=False):
    rows,count=readfiles(('mix0dual','mix50dual','exch','exch2','dual0lean'))
    for j,B in sorted(rows.items()):
        if where and j not in where:continue
        options={}
        k,row,spec,a=family(j)
        labels0=labels(k)
        for tag,n,delta in B:
            v=bestat(delta,46)
            if v<=0:continue
            options[tag]=(v,n,tag,labels0.get(tag,[])[:4])
        if not options:continue
        view=sorted(options.values(),key=lambda e:(-e[0],e[1]))[:4]
        print(j,row['f'],count[j],view)
        if solo:print(*spec['grid'],sep='\n')
if __name__=='__main__':
    from exchange26 import proposals
    scan(list(map(int,sys.argv[1:])))

