from lab24 import *
import argparse
def stats(a,k):
    b=a.reshape(-1,400,24)
    changes=np.stack([b[:,:,2]!=b[:,:,8],b[:,:,3]!=b[:,:,9]],2)
    features=[]
    for j in (0,1):
        x=b[:,:,16+j];v=b[:,:,2+j];u=b[:,:,8+j]
        pot=np.isin(x,k.pots);shelf=np.isin(x,k.counters);go=np.isin(x,k.goals)
        features.extend([b[:,:,j+12],b[:,:,j+14],changes[:,:,j]&pot&(v==3),changes[:,:,j]&pot&(u==9),changes[:,:,j]&go&(v==9),changes[:,:,j]&shelf,(u==5),(u==9),(v==3)])
    features+=[np.min(b[:,:,4:6],axis=2)==0,b[:,:,11]>0,b[:,:,18]>=10,b[:,:,19]>np.arange(400)]
    return np.stack([s.sum(1)for s in features],1)
def game(tr,i,j,k):
    a=tr[i,j]
    for t,r in enumerate(a):
        if not (r[2]!=r[8]or r[3]!=r[9]or t%25==0 or ((r[12]or r[13])and t%8==0)):continue
        print(t,' '.join(f'{s//4}'+('^v><'[s%4])+('-obs'[[1,3,5,9].index(h)])+('udrl.I'[p]) for s,h,p in ((r[0],r[2],r[6]),(r[1],r[3],r[7]))),'p',*r[4:6],','.join(str(x%128)+'/'+'-obs'[[1,3,5,9].index(x//128)] for x in r[20:]if x),r[18],int(r[19]>t))
def compare(m,other,show=None):
    from dynamics import initial
    from core import kitchen
    k=kitchen(initial(public()[m],0))
    K=D/'gaps'
    print('n score, blocked stand fed scooped served exchange carrying D S O (own then peer), ready shelves group escape')
    for p in (K/other).glob(f'{m}_*.npz'):
        q=K/'base'/p.name
        if not q.exists():continue
        name=p.stem.split('_',1)[1]
        if show and name!=show[0]:continue
        for a in [q,p]:
            tr=np.load(a)['tr']
            sc=tr[:,:,:,10].sum(2);w=stats(tr,k)
            if show:
                i,j=map(int,show[1:])
                print(a.parent.name,sc,flush=True)
                if a.parent.name!=show[3] if len(show)>3 else False:continue
                game(tr,i,j,k);continue
            print(name[5:],a.parent.name,sc.sum(),*np.round(w.mean(0)).astype(int).tolist())
if __name__=='__main__':compare(int(sys.argv[1]),sys.argv[2],sys.argv[3:])
