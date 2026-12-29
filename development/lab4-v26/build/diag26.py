from rollinfo25 import *
def summary(t,k):
    x=t[:,:,2:4];y=t[:,:,8:10]
    turn=t[:,:,6:8];f=t[:,:,16:18];move=t[:,:,14:16]
    g=(x!=y)
    fed=(x==3)&(y==1)&np.isin(f,k.pots)
    served=(x==9)&np.isin(f,k.goals)&(y==1)
    pickup=(x==1)&np.isin(f,tuple(k.counters))&g
    setdown=(y==1)&np.isin(f,tuple(k.counters))&g
    # No useful event within 42 steps
    productive=(fed|(y==9)&g|served).any(2)
    seq=np.zeros((len(t),400),'i')
    for j in range(400):seq[:,j]=np.where(productive[:,j],0,seq[:,j-1]+1)
    l=((seq>35).sum(1))
    return np.column_stack([served.sum((1,2)),fed.sum(1),served.sum(1),pickup.sum(1),setdown.sum(1),t[:,:,12:14].sum(1).max(1),l,(move>0).sum(1)[:,1]])
def show(m,tag='base',name='probe',detail=False):
    k=kitchen(initial(public()[m],31))
    print('m',m,'score feeds_u,v served_u,v pick_u,v drops_u,v contact idle35 mate_still')
    for key in ['core','bc','evolve','cold','meals']:
        arr=[]
        for n in (BC if key=='bc'else deck(key,m)):
            if not path(tag,m,n,name).exists():continue
            t=get(tag,m,n,name);row=summary(t,k)
            if detail and key=='meals':print(n,*np.round(row.mean(0),1))
            arr.append(row)
        if arr:print(key,*np.round(np.concatenate(arr).mean(0),1))
if __name__=='__main__':
    for m in sys.argv[1:]:show(int(m),detail=False)
