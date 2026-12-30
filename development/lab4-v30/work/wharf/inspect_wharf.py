from runner import B,setup30 as s
import numpy as np
from collections import defaultdict
print(s.public()[2]['grid'])
with np.load(B/'wharf30_swift.npz',allow_pickle=False) as tab:
    print([(k,tab[k].shape,tab[k].dtype.str,int(tab[k].max()),int(tab[k].min())) for k in tab.files])
    print('boxes',tab['boxes'])
rows=defaultdict(list)
for f in sorted((B.parent/'studies'/'chalk'/'islet').glob('2-*.json')):
    d=s.read(f)
    if d['group'] not in ('ppo','mid','hand','rule','bc'):continue
    with np.load(f.with_suffix('.npz'),allow_pickle=False)as t:
        tr=t['tr'].reshape(-1,400,24)
    left=tr[:,0,0]//4%5<2
    x=tr[left];a=np.asarray(d['orders']).ravel()[left]
    first=np.where(x[:,:,10].sum(1)>0,x[:,:,10].argmax(1)+1,400)
    def show(t):
        u=x[:,:t,:];hand=u[:,:,3];hold=u[:,:,9]
        return np.array([(hand!=hold).sum(1),((hand==3)&(hold==1)).sum(1),((hand==5)&(hold==9)).sum(1),((u[:,:,1]//4)[:,1:]!=(u[:,:,1]//4)[:,:-1]).sum(1),(u[:,:,4]<20).sum(1),(u[:,:,5]<20).sum(1),((hand==5)&(hold==1)).sum(1),(u[:,:,19]==3).sum(1)])
    features=np.row_stack([a,first,show(45),show(80)])
    rows[d['group']].append(features)
    print(d['group'],d['name'],a.round(1).tolist(),first.tolist(),'f45',features[2:10].mean(1).round(1).tolist(),'f80',features[10:].mean(1).round(1).tolist())
for g,v in rows.items():
    f=np.column_stack(v)
    print(g,f.shape,np.percentile(f,[10,50,90],axis=1).round(1).tolist())
