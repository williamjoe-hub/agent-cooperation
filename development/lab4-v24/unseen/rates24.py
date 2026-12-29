"""Events and agreement on traces, prior to any intervention."""
from bench import *
import freight24 as f
def main():
    rows=[]
    for p in DATA.glob('*-2-team.dat'):
        j=int(p.name.split('-')[0])
        if j>=int(sys.argv[1]):continue
        pack=read(p)
        k=core.kitchen(initial(pack['m'],0))
        if not f.kind(k):continue
        for v,tr in enumerate(pack['traces']):
            i=v//pack['n'];born=False
            watch=f.History()
            frames=[]
            for t,x in enumerate(tr):
                if x[9]:continue
                if not born:born=True;continue
                watch.see(k,x[:6],i,f.kind(k)==2)
                if watch.n:
                    frames.append((t,watch.n,watch.events,min(watch.err)/watch.n,watch.short,watch.active and watch.n>=12))
                watch.a=x[6]
            if not frames:continue
            key='rule'if pack['name']in RULES else 'PG'if pack['name']=='adjusted'else 'BC'
            rows.append((key,np.asarray(frames).T))
        if mem()[-1]>260:purge()
    for threshold in [.07,.09]:
        for n in (0,15,20,24,28,31,35,40,44,50,55,65):
            groups={key:[]for key in ('rule','BC','PG')}
            for key,array in rows:
                t,tt,ev,rate,recent,current=array
                fire=(tt>=n)&(ev>=max(1,n//12))&(rate<=threshold)&(recent<1.3) if n else current>0
                groups[key].append(min(t[fire])if fire.any()else 401)
            summary=[]
            for name,a in groups.items():
                a=np.asarray(a)
                summary.append((name,len(a),int((a<400).sum()),round(np.mean(a[a<400]),1)if (a<400).any()else None,int((a<80).sum())))
            print(threshold,n,*summary,flush=True)
if __name__=='__main__':main()
