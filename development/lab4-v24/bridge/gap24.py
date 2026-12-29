from audit_ferry24 import *
def initial_gap(m,g):
    for job in jobs(g,m,4):
        d=cached(*job,None,True);k=kitchen(initial(d['map'],0))
        b,o=k.plates[0],k.onions[0]
        for j,r in enumerate(d['runs']):
            if r['left']:continue
            log=d['traces'][j];i=r['role'];last=-100
            for t,w in enumerate(log[:-35]):
                if t<last+24:continue
                s,q,h,v,ts,items=w[i],w[1-i],w[2+i],w[3-i],w[4],w[5]
                if h!=3 or max(ts)!=21 or min(ts)>10 or v==5 or any(a==5 and c in k.bridge for c,a in items):continue
                p=k.pots[ts.index(21)]
                if k.first[p][s]!=5:continue
                period=next((idx for idx,f in enumerate(log[t:])if f[3-i]==5 or any(a==5 and c in k.bridge for c,a in f[5])),400-t)
                delay=sum(f[7-i]==4 for f in log[max(0,t-13):t])
                nplate=sum(l[3-i]==5 and f[3-i]!=5 for l,f in zip(log[:t],log[1:t+1]))
                last=t
                yield [job[0],job[1],j,r['score'],t,b,o,k.dist[b][q],k.dist[o][q],k.link[b,o],v,min(ts),period,delay,nplate]
if __name__=='__main__':
    for m in ('h','8'):
        rows=[]
        for g in ['dev','val','cold','checknew','unseen2','rules']:rows.extend(initial_gap(m,g))
        print(m,len(rows),sum(r[-3]>21 for r in rows),sum(r[-3]>60 for r in rows),flush=True)
        for row in rows:
            if row[-3]>40:print(*row)
        save(D/f'gap-{m}.json',dict(rows=rows))

