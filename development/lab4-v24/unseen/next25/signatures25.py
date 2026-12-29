"""Measure partner progress and forecast agreement on the development observations."""
from paired25 import *
import orbit25 as orbit
def describe(k,v,tr,points=(25,55,99,180,370)):
    i=v//2
    w=orbit.History()
    out=[]
    for t,row in enumerate(tr):
        if row[9]or not t or tr[t-1][9]:continue
        w.track(k,row[:6],i)
        w.a=row[6]
        if w.n in points:
            model,err=w.estimated()
            out.append((w.n,min(w.err25)/w.n,err,1-w.evidence/w.n,w.moves/w.n,w.acted/w.n,w.success/w.n,*model))
    return out
def main():
    cfg={}
    for j in ranges(sys.argv[1]):
        for group in sys.argv[2].split(','):
            who=name_for(j,group)
            data=load(j,who,2,'united24')
            k=core.kitchen(initial(data['m'],0))
            rows=[describe(k,v,tr)for v,tr in enumerate(data['traces'])]
            m=min(len(a)for a in rows)
            stat=np.array([r[:m]for r in rows])
            means=stat.mean(axis=0)
            print(j,FAMS[j%4],who,data['scores'],flush=True)
            for v in means[[0,min(2,m-1),-1]]:print(' ',*map(lambda x:round(float(x),3),v),flush=True)
            cfg[f'{j}-{who}']=dict(rows=rows,mean=means.tolist())
        if j%4==1:purge()
    dest=D/f'signatures-{sys.argv[2]}.json'
    dest.write_text(json.dumps(cfg),encoding='utf8')
if __name__=='__main__':main()
