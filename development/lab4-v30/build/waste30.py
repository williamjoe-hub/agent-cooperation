from setup30 import *
import collections
def view(m):
    ds={'rule':[],'other':[]}
    d=HOME/'studies/chalk/islet'
    if not any(d.glob(f'{m}-*.npz')):d=V/'studies/chalk/gale'
    for f in sorted(d.glob(f'{m}-*.npz')):
        group=read(f.with_suffix('.json'))['group']
        g='rule'if group=='rule'else 'other'
        with np.load(f)as p:x=p['tr'].reshape(-1,400,24)
        last=x[:,-1]
        hot=(last[:,4:6]<=1).sum(1)-((last[:,8:10]==9)&(last[:,2:4]==5)).sum(1)
        hand=(last[:,8:10]==9).sum(1)
        cook=((last[:,4:6]>1)&(last[:,4:6]<=8)).sum(1)
        total=x[:,:,10].sum(1);dry=400-(x[:,:,10]*np.arange(1,401)).max(1)
        stale=(x[:,-12:,4:6]==0).all(1).sum(1)
        ds[g].extend(np.stack((total,dry,dry>60,hand,hot,cook,stale,hand+hot+cook>0),1))
    return ds
if __name__=='__main__':
    print('orders dry >60 holding ready 7steps ready12t near')
    for i in [7,9,0,1,2,3,4,5,6,8]:
        r=view(i);print(i,*[' '.join('%.2f'%c for c in np.mean(np.array(r[g]),axis=0))for g in ['other','rule']])

