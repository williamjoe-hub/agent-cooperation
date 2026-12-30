from evidence import *
import wharfTest as dp
dp.TABLE=B/'wharf30_swift.npz'
for f in sorted((B.parent/'studies'/'chalk'/'islet').glob('2-*.json')):
    d=s.read(f)
    if d['group'] not in ('ppo','mid','hand','rule','bc'):continue
    with np.load(f.with_suffix('.npz'),allow_pickle=False)as tt:tr=tt['tr']
    for i,y in enumerate(tr):
        for uid,x in enumerate(y):
            if x[0,0]//4%5>=2:continue
            w=Track();a=Arrival()
            first=None;event=None
            for t,v in enumerate(x[:61]):
                z=unpack(v,i)
                w.observe(k,z,i,t);a.watch(k,z,i,t,w.last)
                if max(z[4])<=20 and not w.sold and not event:
                    r,b,u,pg,cold=a.vote(k,z,i,t,2,bank(src/'fit25_arrival10.npz'))
                    event=[t,w.still,min(w.bad),w.strong(),w.other(),w.moved,sum(w.stats[1][5:8]),min(z[4]),z[i+2],int(v[19]),int(v[6]),dp.answer(z,i,t),round(float(r+b),2),d['orders'][i][uid],d['name']]
                    rows[d['group']].append(event)
                    if d['orders'][i][uid]<11 or w.still>=16 and d['group'] in ('bc','rule','ppo'):print(d['group'],event)
                w.last=int(v[6])
for g,l in sorted(rows.items()):
    a=np.asarray([v[:11]for v in l])
    mask=(a[:,6]==0)&(a[:,1]>=14)&(a[:,7]<=9)&(a[:,8]==5)&(a[:,10]!=2)
    from collections import Counter
    print(g,len(l),'mask',sum(mask),'qty',Counter((v[2],v[3],v[4])for v,ok in zip(l,mask)if ok),'scores', [int(v[13])for v,ok in zip(l,mask)if ok])
