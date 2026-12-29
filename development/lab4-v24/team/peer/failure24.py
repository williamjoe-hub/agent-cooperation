"""Flow accounting on baseline traces, usable with pre-existing V22 terrain diagnostics."""
from pathlib import Path
import json,gzip,pickle,zlib,sys,statistics
D=Path(__file__).resolve().parent
R=D.parents[2]
def old(sub):
    for p in (R/'lab4-v22/terrain/cache').glob(sub+'_*_0.json.gz'):
        data=json.loads(gzip.decompress(p.read_bytes()))
        for row in data['runs']:
            tr=row['trace']
            yield data['fam'],data['who'],data['seed'],row['role'],row['score'],tr,data['map']
def new(files):
    for p in sorted((D/'data').glob(files)):
        data=pickle.loads(zlib.decompress(p.read_bytes()))
        for t,tr in enumerate(data['traces']):
            yield data['map']['family'],data['who'],data['j'],t//data['n'],data['scores'][t],tr,data['map']
def stats(fam,who,j,i,score,tr,m):
    def role(p):
        norm=0;bad=0;idle=0;filled=0;scoops=0;served=0;wait=0;traps=0
        span=0;maxspan=0
        for z,n in zip(tr,tr[1:]):
            h,v=z[p+2],n[p+2]
            if h==3 and v==1 and any(a>20 and a>b for a,b in zip(z[4],n[4])):filled+=1
            if h==5 and v==9:scoops+=1
            if h==9 and v==1 and z[8]>0:served+=1
            if h==v:
                span+=1;maxspan=max(maxspan,span)
                if z[p]==n[p]:idle+=1
                if z[p]//4==n[p]//4:wait+=1
            else:span=0
            if z[p]==n[p] and z[2:5]==n[2:5]:traps+=1
            if h!=1 and v==1 and z[5]!=n[5]:bad+=1
        return filled,scoops,served,idle,wait,traps,maxspan,bad
    st=0;long=0;flat=0
    for z,n in zip(tr,tr[1:]):
        if z[4]==n[4]:st+=1;long=max(long,st)
        else:st=0
        if st>=13:flat+=1
    aff=sum(b==a or a==0 and b<=1 for a,b in ((min(z[4]),max(z[4]))for z in tr))
    late=sum(min(z[4])==0 for z in tr)
    cold=sum(min(z[4])>=21 for z in tr)
    return [score,late,cold,long,flat,*role(i),*role(1-i)]
def assess(data,detail=False):
    H=['deliv','late','cold','maxF','flat','myO','myB','myX','myId','myW','myT','myM','myD','foO','foB','foX','foId','foW','foT','foM','foD']
    rows=list(data);table={}
    for row in rows:
        fam,who,j,i,score,tr,m=row
        key=who if detail else fam
        table.setdefault(key,[]).append(stats(*row))
    print(' '.join(f'{h:>5}'for h in H))
    for key,vals in sorted(table.items()):
        print(' '.join(f'{sum(a)/len(a):5.1f}' for a in zip(*vals)),key,len(vals),sum(v[0]==0 for v in vals))
    for row in sorted(rows,key=lambda r:r[4])[:10]:
        fam,who,j,i,score,tr,m=row
        print(fam,who,j,i,*stats(*row))
if __name__=='__main__':
    key=sys.argv[1]
    assess(old(key) if '-' not in key else new(key),len(sys.argv)>2)

