"""Count bottleneck stalls without importing learned partners or loading their weights."""
import sys,pickle,zlib
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent

def scenes(j,model):
    saved=D.parent/'data' if model=='united24' else D/'data'
    for p in sorted(saved.glob(f'{j}-*-2-{model}.dat')):
        key=p.stem.split('-')[1]
        if key not in {'mint','glow','peach','quartz','tide','jasper','luna','clay','adjusted'}:continue
        yield key,pickle.loads(zlib.decompress(p.read_bytes()))

def explain(j,model):
    for name,d in scenes(j,model):
        w=len(d['m']['grid'][0])
        for v,tr in enumerate(d['traces']):
            i=v//2
            times=[-1]+[t for t,x in enumerate(tr)if x[8]]+[400]
            dry=[-1]+[t for t,(x,y)in enumerate(zip(tr,tr[1:]))if x[2:4]!=y[2:4]]+[399]
            gap=max((b-a,a+1,b)for a,b in zip(times,times[1:]))
            fixed=sorted(((b-a,a+1,b)for a,b in zip(dry,dry[1:])),reverse=True)
            contacts=[]
            for h,a,b in fixed:
                if h<19:break
                pair=Counter((x[i]//4,x[1-i]//4)for x in tr[a:b+1])
                (p,q),n=pair.most_common(1)[0]
                if abs(p%w-q%w)+abs(p//w-q//w)>2:continue
                contacts.append(f'{a}-{b}({p},{q})*{n}h{tr[a][i+2]}{tr[a][3-i]}')
            if contacts or gap[0]>=140:
                print(j,name,v,d['scores'][v],gap[0],*contacts[:3])
def main():
    for value in sys.argv[1].split(','):
        ns=map(int,value.split(':'))
        for j in range(*ns):explain(j,sys.argv[2])
if __name__=='__main__':main()
