"""Analyze voluntary abstention when movement has not established a productive schedule."""
from b26 import *
def table(src,tag):
    data=[]
    folder=W/'studies'/src
    for f in sorted((folder/tag).glob('9-*.json')):
        row=read(f);who=row['name']
        v=read(folder/'tray2'/f.name)
        baseline=read(folder/'base'/f.name)
        if who.startswith('bc') or who in RULES:continue
        tr=np.load(f.with_suffix('.npz'))['tr'].reshape(-1,400,24)
        origin=np.asarray(baseline['orders']).ravel();actual=np.asarray(row['orders']).ravel()
        debug=v['debug']
        for j,o in enumerate(debug):
            if o.get('kind')!='tonic':continue
            t=o['t'];h=tr[j,:t];pos=h[:,1]//4
            s=tr[j,t];action=s[3];site=s[1]//4
            pick=int((h[:,3]!=h[:,9]).sum())
            food=int(((h[:,3]!=3)&(h[:,9]==3)).sum())
            feed=int(((h[:,3]==3)&(h[:,9]!=3)&np.isin(h[:,17],(6,32))).sum())
            dish=int(((h[:,3]!=5)&(h[:,9]==5)).sum())
            moving=(1-h[:,15]).mean();jam=h[:,12].sum();left=(pos%9<=2).mean()
            right=(pos%9>=6).mean();east=(pos==52).sum();west=(pos==10).sum()
            still=(np.all(pos==site)and t or int((pos[::-1]!=site).argmax()))
            maximum=max(Counter(pos.tolist()).values())
            items=np.sum(h[:,3]==3)
            hold=(np.all(h[:,3]==action)and t or int((h[::-1,3]!=action).argmax()))
            q=locals();keys=('t','action','site','pick','food','feed','dish','moving','jam','left','right','east','west','still','maximum','items','hold')
            data.append([*(q[k]for k in keys),actual[j],origin[j],int(who.startswith('pg'))])
    a=np.asarray(data)
    return dict(zip(keys+('y','b','pg'),a.T))
def criteria(row):
    w=row
    t=w['t'];h=w['action'];p=w['site'];moving=w['moving'];still=w['still'];hold=w['hold']
    groups={'all':t>0,'early':t<30,'late':t>=30,'fed':w['feed']>0,'no visits':w['pick']==0,
         'stationary':moving<.40,'moved<55':moving<.55,'first':w['pick']==1,
         'onion':h==3,'new onion':(h==3)&(w['feed']==0),'plate':h==5,'empty':h==1,
         'west':w['left']>.50,'at west':p%9<=2,'west station':p==10,'east station':p==52,
         'persist':still>=3,'hold':hold>=12,'close':w['maximum']>.40*t,
         'west slow':(moving<.55)&(p%9<=2),'west slow-food':(moving<.65)&(h==3)&(w['feed']==0),
         'both sides':np.isin(p,[10,52])&(still>=2),'jam':w['jam']>0,
         'young early':(t<30)&(w['feed']==0),'young slow':(moving<.65)&(w['feed']==0),
         'young infrequent':(w['pick']<2)&(w['feed']==0)&(moving<.55),'either':(h==3)&(still>=1)&(w['feed']==0),
         'station':(np.maximum(w['east'],w['west'])>=4)&(w['feed']==0),
         'station long':(np.maximum(w['east'],w['west'])>=6)&(w['feed']==0),
         'same long':(still>=6)&(w['feed']==0),'west strong':(w['west']>=4)&(w['feed']==0)}
    def stats(mask):
        mask&=w['pg']>0
        d=w['y']-w['b'];z=(w['y']==0).astype(int)-(w['b']==0)
        return (int(mask.sum()),int(d[mask].sum()),int(z[mask].sum()))
    return {n:stats(v)for n,v in groups.items()}
if __name__=='__main__':
    guard(4200);a=criteria(table('dev',sys.argv[1]));b=criteria(table('rehearsal',sys.argv[1]))
    for n in a:print(n,a[n],b[n])
