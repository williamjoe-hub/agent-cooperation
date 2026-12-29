from fastgate26 import *
def rolls(x):
    idx=np.broadcast_to(np.arange(x.shape[1])[None,:],x.shape)
    reset=np.maximum.accumulate(np.where(x,idx+1,0),axis=1)
    return np.roll(np.maximum(0,idx+1-reset),1,axis=1)
def first(x,c):
    y=x & (np.arange(x.shape[1])[None,:]>=c)
    return np.where(y.any(1),y.argmax(1),400)
def trigger(o):
    z=o.tr;p=z[:,:,0]//4;q=z[:,:,1]//4
    h=z[:,:,2];g=z[:,:,3]
    inc=(z[:,:,2:4]!=z[:,:,8:10])
    station=(np.isin(z[:,:,16:18],[32,6,17])&inc).any(2)
    empty=rolls(station);hold=rolls(inc[:,:,0]);stuck=rolls(~z[:,:,15].astype(bool))
    stock=np.logical_and(z[:,:,20:24]>0,z[:,:,20:24]<82).sum(2)
    own=(z[:,:,12]>0);bump=rolls(~own)
    lag=rolls(z[:,:,10]>0)
    other=rolls(inc[:,:,1])
    time=np.arange(400)[None,:]
    sold=np.cumsum(z[:,:,10],axis=1)
    stages=np.min(z[:,:,4:6],axis=2)
    return {
        'hard_12':first((hold>=12)&(stuck>=4),20),
        'hard_24':first((hold>=24)&(stuck>=5),24),
        'hold_18':first(hold>=18,30),
        'hold_28':first(hold>=28,29),
        'hold_42':first(hold>=42,43),
        'idle_38':first(empty>=38,44),
        'idle_55':first(empty>=55,56),
        'sale_92':first(lag>=92,93),
        'sale_118':first(lag>=118,119),
        'lost_108':first((sold==0)&(time>=108),108),
        'lost_146':first((sold==0)&(time>=146),146),
        'stall_30':first((hold>=20)&(other>=20),30),
        'bump_6':first(bump>=6,14),
        'hitch':first((empty>=41)|(hold>=27)|(bump>=7),32),
        'dry':first(((empty>=34)&(stock==0))|(hold>=34),33),
        'late':first((lag>=99)&(h!=9)&(g!=9),100),
        'stale':first(((empty>=48)&(hold>=16))|(hold>=33)|(bump>=10),34),
    }
def run(model,name,at,flags):
    o=Roller(9,model,selection='pg,aurora,mosaic,garden,raw')
    s=trigger(o);weak=o.group!='raw'
    print(name,at,len(o.base),'base',np.round(o.base[weak].mean(),3),'raw',np.round(o.base[~weak].mean(),3))
    for k,v in s.items():
        if k not in flags and flags:continue
        if available()<4200:guard(4200)
        z=o.test(name,at,v,config=1)
        b=z[:,0];d=b-o.base
        print(name,k,int((v<400).sum()),'gain',round(d.mean(),3),'weak',round(d[weak].mean(),3),'raw',round(d[~weak].mean(),3),'zero',int((b==0).sum()),'better',int((d>0).sum()),'worse',int((d<0).sum()),flush=True)
if __name__=='__main__':
    guard(4200);run(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4:])

