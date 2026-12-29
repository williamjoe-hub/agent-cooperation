"""Compact paired scores by terrain, counterpart and direction of change."""
import statistics,sys,pickle,zlib
from pathlib import Path
D=Path(__file__).resolve().parent/'data'
def load(path):return pickle.loads(zlib.decompress(path.read_bytes()))
def group(k):
    if k in ('balanced','delivery','patient'):return 'Rule'
    if k=='adjusted':return 'PG'
    if k in ('fixed','decisive','broad'):return 'BC'
    return 'BCgen'
def result(variant,split,n,cols=0):
    lo,hi={'fit':(0,12),'test':(12,24),'all':(0,24),'extra':(24,36),'transfer':(36,54),'practice':(54,66),'final':(66,90),'alley':(90,102),'alley-dev':(90,96),'alley-test':(96,102)}[split]
    table={}
    for path in D.glob(f'*-{n}-{variant}-0.dat'):
        j,name=path.stem.split('-')[:2]
        if not lo<=int(j)<hi:continue
        base=load(D/f'{j}-{name}-{n}-v22-0.dat')
        new=load(path)
        g=group(name)
        f=base['map']['family']
        labels=['ALL',g,f]
        if cols>0:labels+=[f'{g}/{f}']
        if cols>1:labels+=[f'{j.zfill(2)}/{name}']
        for key in labels:table.setdefault(key,[]).extend(zip(base['scores'],new['scores']))
    print(variant,flush=True)
    for key,rows in sorted(table.items()):
        x,y=zip(*rows);diff=[b-a for a,b in rows]
        w=sum(d>0 for d in diff);l=sum(d<0 for d in diff)
        dev=statistics.stdev(diff)/len(rows)**.5
        print(f'{key:18} {len(rows):>3} {sum(x)/len(rows):6.3f} -> {sum(y)/len(rows):6.3f}  {sum(diff):+4} ({sum(diff)/len(rows):+.3f} ±{1.96*dev:.3f}) W/L {w}/{l} 0s {x.count(0)}->{y.count(0)}')
if __name__=='__main__':
    for v in sys.argv[1].split(','):result(v,sys.argv[2],int(sys.argv[3]),int(sys.argv[4])if len(sys.argv)>4 else 0)

