from evidence import *
import wharfTest as dp
dp.TABLE=B/'wharf30_swift.npz'
for f in sorted((B.parent/'studies'/'chalk'/'islet').glob('2-*.json')):
    d=s.read(f)
    if d['group'] not in ('mid','hand'):continue
    with np.load(f.with_suffix('.npz'),allow_pickle=False)as tt:tr=tt['tr']
    for i,y in enumerate(tr):
        for uid,x in enumerate(y):
            if x[0,0]//4%5>=2 or d['orders'][i][uid]>=10:continue
            if d['orders'][i][uid]==0:continue
            print(d['name'],i,uid)
            w=Track();start=0
            for t,v in enumerate(x):
                z=unpack(v,i)
                w.observe(k,z,i,t)
                if t>=29 and w.fed>=6 and w.moved>=.11*t and not w.strong() and w.other() and min(w.bad)>=.12*t and (w.sold or max(z[4])<=20) and not start:start=t
                w.last=int(v[6])
                if w.still>=8 and w.dry>=10 and min(z[4])==0:
                    print(t,'*'if start else ' ',*v[:6], 'stk',''.join(str(i)+('d' if h==5 else 'o') for i,h in z[5]),'move',int(v[6]),dp.answer(z,i,t),int(v[7]),'type',int(v[19]),w.dry,w.still,'bad',min(w.bad),w.other());break# )

