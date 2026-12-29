"""Paired order diagnostics, stratified by role and family. No actor import needed."""
from pathlib import Path
import sys,pickle,zlib,json,hashlib
import numpy as np
D=Path(__file__).resolve().parent
DATA=D/'data'
def load(p):return pickle.loads(zlib.decompress(p.read_bytes()))
FAMS='open ring bottleneck multiroom'.split()
RULES='balanced delivery patient'.split()
BC='mint glow peach quartz tide jasper luna clay'.split()
TEST='delta kiwi bronze lagoon sky scout lilac pilot porter olive drift sienna'.split()
def score(rows,resamples=5000):
    order=np.asarray([[c['base'],c['score']]for c in rows],dtype='f')
    gap=order[:,1]-order[:,0]
    averages=np.asarray([gap[[i for i,c in enumerate(rows)if c['j']==j]].mean()for j in sorted({c['j']for c in rows})])
    rng=np.random.default_rng(249708)
    draws=averages[rng.integers(len(averages),size=(resamples,len(averages)))].mean(1)
    return dict(maps=len(averages),episodes=len(rows),orders=order.sum(0).astype(int).tolist(),mean=order.mean(0).tolist(),std=order.std(0).tolist(),
                zeroes=(order==0).sum(0).tolist(),win_draw_loss=[int((gap>0).sum()),int((gap==0).sum()),int((gap<0).sum())],
                delta=float(gap.mean()),map_delta=float(averages.mean()),confidence95=np.percentile(draws,[2.5,97.5]).tolist(),
                touched=sum(c['used']>0 for c in rows),total_steps=400*len(rows))
def main():
    maps=range(*map(int,sys.argv[1].split(':')))
    groups=sys.argv[2].split(',')
    n=int(sys.argv[3])
    old,var=sys.argv[4].split(',')
    out=[]
    for j in maps:
        for g in groups:
            names={'rule':[RULES[j%3]],'all':RULES,'bc':[BC[(j+j//8*3)%len(BC)]],'test':[TEST[(j+j//12*5)%len(TEST)]]}.get(g,[g])
            for name in names:
                path=lambda x: DATA/f'{j}-{name}-{n}-{x}.dat'
                a,b=map(load,[path(old),path(var)])
                assert a['m']==b['m'] and a['name']==name and b['n']==n
                for v,(x,y) in enumerate(zip(a['traces'],b['traces'])):
                    assert x[0][:6]==y[0][:6] and len(x)==len(y)==400
                    base=sum(row[8]for row in x);score1=sum(row[8]for row in y)
                    assert base==a['scores'][v] and score1==b['scores'][v]
                    assert all(type(row[6])is int and 0<=row[6]<6 for row in y)
                    touch=next((idx for idx,row in enumerate(y)if row[-1]),None)
                    first=next((idx for idx,(u,t)in enumerate(zip(x,y))if u[6]!=t[6]),None)
                    out.append(dict(j=j,family=FAMS[j%4],seed=6052991+1973*j,peer=name,role=v//n,episode=v%n,
                            base=base,score=score1,used=y[-1][-1],first_override=touch,first_change=first))
    total=score(out)
    by={}
    for key in ('family','role','peer'):
        by[key]={k:score([x for x in out if x[key]==k])for k in sorted({x[key]for x in out})}
    result=dict(baseline=old,variant=var,total=total,groups=by,rows=out)
    print(json.dumps(total))
    if len(sys.argv)>5:
        (D/sys.argv[5]).write_text(json.dumps(result,indent=1),encoding='utf8')
if __name__=='__main__':main()
