from evidence import *
for f in sorted((B.parent/'studies'/'chalk'/'islet').glob('2-*.json')):
    d=s.read(f)
    if d['group'] not in ('ppo','mid','hand','rule','bc'):continue
    with np.load(f.with_suffix('.npz'),allow_pickle=False)as tt:tr=tt['tr']
    for i,y in enumerate(tr):
        for uid,x in enumerate(y):
            if x[0,0]//4%5>=2:continue
            w=Track()
            first=None;stall=[];seenp=set();drop=0
            for t,v in enumerate(x):
                z=unpack(v,i)
                w.observe(k,z,i,t)
                if v[3]==3 and v[9]==1:
                    if v[17] in k.pots:seenp.add(int(v[17]))
                    else:drop+=1
                if t==24:
                    rows[d['group'],t].append([w.other(),min(w.bad),w.sold,w.ready,w.fed,sum(w.stats[1][5:8]),w.moved,len(seenp),w.strong(),max(z[4])<=20,min(z[4])<=20,int(v[19]==18),any(c not in (7,12,17)for c,h in z[5])])
                if t>=25 and w.dry>=18 and min(z[4])==0 and not stall:stall=[t,w.fed,w.sold,w.dry,w.still,w.moved,min(w.bad),drop,seenp.copy(),z]
                if t>=30 and w.fed>=5 and len(seenp)>=2 and sum(w.stats[1][5:8])==0 and w.other() and not first:first=t 
                w.last=int(v[6])
            if d['group']in ('mid','hand') and d['orders'][i][uid]<11:
                print(d['name'],i,uid,d['orders'][i][uid],'trigger',first,stall)
            rows[d['group'],400].append([first or 404,d['orders'][i][uid],stall[0]if stall else 404,(stall[7] if stall else 200),len(stall[8])if stall else 0])
for (g,t),x in sorted(rows.items()):
    a=np.asarray(x)
    if t==24:
        oth,bad,sold,ready,fed,drop,moved,pots,strong,both,one,switch,unsupported=a.T
        mask=(strong==0)&(drop==0)&(fed>=3)&(pots==2)&(moved>=1)
        print(g,t,len(x),'mask',int(mask.sum()),'other',int((mask&(oth>0)).sum()),'bridge',int((mask&(switch>0)).sum()))
    else:
        first,sc,stall,drop,pots=a.T
        sm=(stall<360)&(drop<2)&(pots==2)
        print(g,'qualified',sum(first<60), 'delay',sum(sm),'scores',sc[sm].tolist())
