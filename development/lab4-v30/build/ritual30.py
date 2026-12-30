"""Inventory and critical interaction breakdown, using only open development games."""
from setup30 import *
from pierboard30 import tr
from collections import Counter,defaultdict

def unpack(k,Z,i):
    # Stored traces have the controlled player first in either role.
    hand=Z[:,2+i];pose=Z[:,i];actions=Z[:,6+i]
    hit=(actions==5)
    cell=pose//4+np.array([-k.w,k.w,1,-1])[pose%4]
    mask=(hand!=np.roll(hand,-1))&hit;mask[-1]=False
    names={3:'o',5:'p',9:'s'}
    for t in np.flatnonzero(mask):
        h=hand[t];d=cell[t]
        what='grab'if h==1 else 'drop'
        part=names.get(hand[t+1]if h==1 else h,'-')
        if d in k.onions:act='O'
        elif d in k.plates:act='B'
        elif d in k.goals:act='X'
        elif d in k.pots:act='F' if h==3 else 'S'
        else:act=('+'if h==1 else '-')+part
        yield int(t),act,int(d)
def show(k,Z):
    print('orders',Z[:,10].sum())
    for i in (0,1):
        print(i,' '.join(f'{t}{a}{d if a not in "OBX"else ""}'for t,a,d in unpack(k,Z,i)))
def report(root,m,sample=None):
    spec=public()[m]
    k=tr.kitchen(tr.initial(spec,1))
    groups=defaultdict(list)
    for f in sorted(root.glob(f'{m}-*.npz')):
        doc=read(f.with_suffix('.json'))
        with np.load(f)as z:
            for Z in z['tr'].reshape(-1,400,24):groups[doc['group']].append(Z)
    for key,lines in groups.items():
        sels=np.stack(lines)
        print(key,len(lines), np.round(sels[:,:,10].sum(1).mean(),2),'minmax',np.quantile(sels[:,:,10].sum(1),[0,.25,.5,.75,1]).tolist())
        for i in [0,1]:
            freq=Counter()
            for Z in lines:
                for t,a,d in unpack(k,Z,i):freq[a]+=1;freq[f'{a}{d}']+=1
            poses=sels[:,:,i]//4
            jams=(poses[:,1:]==poses[:,:-1])
            near=np.abs(poses-sels[:,:,1-i]//4)
            freq['nm']=int(jams.sum());freq['block']=int((jams&np.isin(near[:,:-1],[1,k.w])&(sels[:,:-1,6+i]<4)).sum())
            print(i,' '.join(f'{a}={v/len(lines):.1f}'for a,v in sorted(freq.items())if v>.11*len(lines)and not a.startswith(('O1','B6','X0'))))
        if key==sample:
            for rank in (.1,.55,.94):
                show(k,sorted(lines,key=lambda z:z[:,10].sum())[int(rank*len(lines))])
if __name__=='__main__':report(HOME/'studies'/sys.argv[1]/sys.argv[2],int(sys.argv[3]),sys.argv[4]if len(sys.argv)>4 else None)

