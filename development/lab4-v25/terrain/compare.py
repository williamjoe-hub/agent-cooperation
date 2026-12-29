"""Small paired map scorer. Does not import the agent."""
import sys,os,zlib,pickle,guard
from pathlib import Path
from collections import Counter,defaultdict
import random,math
RAW=Path(__file__).parent/'samples'
FAMILIES=('open','ring','bottleneck','handoff','multiroom')
CONTROL='v24r'
STYLES=('balanced','delivery','patient')
DEV=('glow','mint','jasper','clay','quartz','tide','peach','luna')
VAL=('delta','kiwi','bronze','lagoon','sky','scout','lilac','pilot','porter','olive','drift','sienna')
def partner(j,p):
    row,kind=divmod(j,5)
    if p.startswith('coach'):return STYLES[(kind+row+int(p[5:]or 0))%3]
    if p.startswith('learn'):return DEV[(3*kind+row+int(p[5:]or 0))%8]
    if p.startswith('hold'):return VAL[(5*kind+row+int(p[4:]or 0))%12]
    if p.startswith('rule'):return STYLES[(j+j//5+int(p[4:]or 0))%3]
    if p.startswith('bc'):return DEV[(j+3*(j//8)+int(p[2:]or 0))%len(DEV)]
    if p.startswith('new'):return VAL[(j+5*(j//12)+int(p[3:]or 0))%len(VAL)]
    return p
def ranges(field):
    out=[]
    for v in field.split(','):
        if ':' in v:out.extend(range(*map(int,v.split(':'))))
        else:out.append(int(v))
    return out
def load(j,who,n,v):
    path=RAW/v/f'{j:03d}-{who}-{n}.dat'
    if path.exists():return pickle.loads(zlib.decompress(path.read_bytes()))
def group(who):return 'rule'if who in STYLES else 'learn'
def summarise(data,key,boot=0):
    by=defaultdict(list)
    for rec in data:by[key(rec)].append(rec)
    for k,rows in sorted(by.items()):
        a=sum(x['old']for x in rows)
        b=sum(x['new']for x in rows)
        n=len(rows)
        z=Counter(int(x['new']>x['old'])-int(x['new']<x['old']) for x in rows)
        pct=sum(x['weight']for x in rows)/n/400
        extra=''
        if boot:
            rd=random.Random(21060042);d=Counter();c=Counter()
            for r in rows:
                d[r['j']]+=r['new']-r['old']
                c[r['j']]+=1
            keys=list(d)
            difs=[]
            for _ in range(boot):
                chosen=rd.choices(keys,k=len(keys))
                difs.append(sum(d[j]for j in chosen)/sum(c[j]for j in chosen))
            difs.sort()
            extra=f' 95% map bootstrap [{difs[int(.025*boot)]:+.3f},{difs[int(.975*boot)]:+.3f}]'
        print(f'{k:<18s}{n:>5d} {a:4d}→{b:4d} {a/n:.3f}→{b/n:.3f} Δ{b-a:+4d} {(b-a)/n:+.3f} W/D/L {z[1]:3d}/{z[0]:3d}/{z[-1]:3d} use {100*pct:4.1f}%{extra}')
def compare(sel,pools,n,new,old=CONTROL,debug=0,boot=0,full=False):
    data=[]
    lost=[]
    for j in ranges(sel):
        for who in dict.fromkeys(partner(j,p)for p in pools.split(',')):
            src=load(j,who,n,old)
            dst=src if old==new else load(j,who,n,new)
            if not src or not dst:
                lost.append((j,who))
                continue
            assert src['seed']==dst['seed'] and src['layout']==dst['layout']
            recs=[]
            for b,(a,c)in enumerate(zip(src['scores'],dst['scores'])):
                i=b//n
                tr=dst['traces'][b]
                recs.append(dict(j=j,family=src['layout']['family'],who=who,p=group(who),i=i,old=a,new=c,weight=tr[-1][-1]))
            if debug>0:
                a=src['scores'];c=dst['scores']
                print(f'{j:3d} {FAMILIES[j%5]:11s} {who:10s} {str(a):18s}→{str(c):18s} {sum(c)-sum(a):+3d} {sum(r["weight"] for r in recs):4d} {dst["decision"]:.2f}/{dst["peak"]:.3f}')
            data.extend(recs)
    print(new,old,'missing',len(lost),lost[:4])
    if full:assert not lost
    summarise(data,lambda x:x['family']+' '+x['p'])
    if debug!=0:
        summarise(data,lambda x:x['who'])
        summarise(data,lambda x:x['p']+' role'+str(x['i']))
    summarise(data,lambda x:'all '+x['p'],boot)
    summarise(data,lambda x:'overall',boot)
    return data
if __name__=='__main__':
    select,pools,n,models=sys.argv[1:5]
    debug=int(sys.argv[5])if len(sys.argv)>5 else 0
    old=sys.argv[6]if len(sys.argv)>6 else CONTROL
    boot=int(sys.argv[7])if len(sys.argv)>7 else 0
    for v in models.split(','):compare(select,pools,int(n),v,old,debug,boot)
