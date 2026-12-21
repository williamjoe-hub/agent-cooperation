from pathlib import Path
import json,sys
import numpy as np
D=Path(__file__).resolve().parent

def gather(tag,mode):
    rows=[]
    for line in (D/(tag+'.jsonl')).read_text().splitlines():
        rec=json.loads(line)
        base=rec['rows']['0']
        new=rec['rows'][str(mode)]
        rows += [(rec['idx'],rec['user'],j//rec['n'],s,t,k,new['peak'],new['wall']/2) for j,(s,t,k) in enumerate(zip(base['scores'],new['scores'],new['count']))]
    return rows

def summarize(rows,by):
    for name in sorted(set(by(x) for x in rows),key=str):
        a=np.array([x[3:] for x in rows if by(x)==name],dtype=float)
        d=a[:,1]-a[:,0]
        print(f'{str(name):>12} {len(a):4} {a[:,0].mean():6.3f} {a[:,1].mean():6.3f} {d.mean():+.3f} {d.sum():+4.0f} {np.sum(d>0):4}W {np.sum(d==0):4}T {np.sum(d<0):4}L {a[:,2].mean():5.1f} {a[:,3].max():4.2f}s {a[:,4].max():4.1f}s')

def report(tags,mode):
    rows=sum([gather(tag,mode) for tag in tags],[])
    print('group         n     base  next   delta   sum   wins/ties/loss     ticks peak_s time_s')
    summarize(rows,lambda x:x[0]);summarize(rows,lambda x:x[1]);summarize(rows,lambda x:'role'+str(x[2]));summarize(rows,lambda x:'all')
if __name__=='__main__':report(sys.argv[2:],int(sys.argv[1]))
