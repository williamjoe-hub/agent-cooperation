from evidence import *
for f in sorted((B.parent/'studies'/'chalk'/'islet').glob('2-*.json')):
    d=s.read(f)
    if d['group'] not in ('ppo','mid','hand','rule','bc'):continue
    with np.load(f.with_suffix('.npz'),allow_pickle=False)as tt:tr=tt['tr']
    for i,y in enumerate(tr):
        for uid,x in enumerate(y):
            if x[0,0]//4%5>=2:continue
            w=Track();a=Arrival()
            bad=0
            for t,v in enumerate(x[:81]):
                z=unpack(v,i)
                w.observe(k,z,i,t);a.watch(k,z,i,t,w.last)
                if t==52:
                    r,b,u,pg,cold=a.vote(k,z,i,t,2,bank(src/'fit25_arrival10.npz'))
                    rows[d['group'],t].append([w.other(),min(w.bad),w.sold,w.ready,w.fed,w.stats[1][5]+w.stats[1][6],w.moved,r+b,u,max(z[4])<=20,min(z[4])<=20,int(v[19]==18),any(c not in (7,12,17)for c,h in z[5])])
                w.last=int(v[6])
for (g,t),x in sorted(rows.items()):
    a=np.asarray(x);oth,bad,sold,ready,fed,drop,moved,bc,pg,both,one,switch,unsupported=a.T
    mask=(oth>0)&(drop<=1)&(fed>=5)&(moved>=6)&(bc<=.65)
    print(g,t,len(x),int(mask.sum()),'other',int(oth.sum()),'bridge',switch.sum(),'plain',int((mask&(switch==0)).sum()),'private',int(unsupported.sum()),'match',int((mask&(unsupported==0)).sum()))
