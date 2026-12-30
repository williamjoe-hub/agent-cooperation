from evidence import *
for f in sorted((B.parent/'studies'/'chalk'/'islet').glob('2-*.json')):
    d=s.read(f)
    if d['group'] not in ('ppo','mid','hand','rule','bc'):continue
    with np.load(f.with_suffix('.npz'),allow_pickle=False)as tt:tr=tt['tr']
    for i,y in enumerate(tr):
        for uid,x in enumerate(y):
            if x[0,0]//4%5>=2:continue
            w=Track();first=aid=lag=0;both=False;dual=0;fast=False
            for t,v in enumerate(x):
                z=unpack(v,i);w.observe(k,z,i,t)
                if max(z[4])<=20:both=True
                if t<=36 and max(z[4])<=20:fast=True
                if max(z[4])<=20 and min(z[4])==0 and z[3-i]==1:dual+=1
                else:dual=0
                if t>=30 and w.other() and not w.strong() and w.fed>=6 and fast and not sum(w.stats[1][5:8]):
                    if dual>=1 and w.dry>=6 and z[i+2]==3 and not aid:aid=t
                    if w.sold and t>=80 and not first and t>=29*w.sold+35:first=t
                    if w.sold and t>=48 and w.dry>=12 and min(z[4])==0 and both and not lag:lag=t
                w.last=int(v[6])
            val=d['orders'][i][uid]
            rows[d['group']].append([aid,first,lag,val])
            if d['group']=='ppo' and any([aid,first,lag]):print(d['name'],val,aid,first,lag)
for g,l in sorted(rows.items()):
    x=np.asarray(l)
    print(g,'count',len(l),'low',sum(x[:,3]<10))
    for n in range(3):
        f=x[:,n];m=(f>0)&(f<240)
        print(n,m.sum(),'mean',np.round(x[m,3].mean() if m.sum() else 0,2),'low',x[m&(x[:,3]<10)].tolist())

