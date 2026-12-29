def solve(states,edges,ptr,cap=31):
    """Minimize completion time for each remaining order count and physical role.

    Picking, passing and filling all increase the potential. Only a delivery
    can decrease it, and that edge uses the preceding order-count layer.
    """
    n=len(states)
    q=np.asarray([progress(z) for z in states],dtype=np.int32)
    src,dst,reward,d,flip=edges.T.copy()
    ptr=np.asarray(ptr,dtype=np.int32)
    elem=np.arange(len(edges),dtype=np.int64)
    cost=(d.astype(np.int64)<<32)+elem
    hi=np.r_[ptr[1:],len(edges)]
    levels=[]
    indices=np.argsort(-q,kind='stable')
    seq=np.argsort(-q[src],kind='stable')
    counts=np.bincount(q)[::-1]
    start=acc=0
    for num in counts:
        if not num:continue
        index=indices[start:start+num]
        start+=num
        sizes=hi[index]-ptr[index]
        pos=np.cumsum(sizes)-sizes
        length=int(pos[-1]+sizes[-1])
        choose=seq[acc:acc+length]
        acc+=length
        # If both cooks interact in one tick, player zero acts first.
        disallow=d[choose]==0
        base=(dst[choose]-reward[choose]*n)*2
        off=np.column_stack((base+flip[choose],base+1-flip[choose]))
        weight=np.column_stack((cost[choose],cost[choose]+disallow*(900<<32)))
        levels.append((index,off,weight,pos))
    size=(cap+2,n,2)
    eta=np.full(size,10000,dtype=np.int32)
    first=np.full(size,-1,dtype=np.int32)
    eta[:2]=0
    tab=eta.ravel()
    for j in range(2,cap+2):
        for index,offset,weight,start in levels:
            val=tab[j*n*2+offset].astype(np.int64)
            val=(val<<32)+weight
            mins=np.minimum.reduceat(val,start)
            eta[j,index]=np.minimum(mins>>32,10000)
            first[j,index]=mins&0xffffffff
        if eta[j].min()>400:
            break
    return eta[1:j+1],first[1:j+1]

