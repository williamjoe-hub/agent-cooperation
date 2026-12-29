"""Coarse bottleneck attribution for existing development counterparts."""
from drive import *

def diagnose(tag,mode,names,verbose=False):
    k=kitchen(initial(MAP,0));aggregate=[];blocks=Counter();alljams=[]
    for n in names:
        data,traces=source(n,tag,mode)
        stalls=0;frozen=0
        stats=np.zeros((len(traces),19),dtype=int)
        large=[]
        for j,tr in enumerate(traces):
            start=0;r=stats[j]
            for t,line in enumerate(tr):
                s,b,h,g,pots,items,u,v,d=line[:9];p=s//4;q=b//4
                new=(tr[t+1] if t<399 else line)
                for chef in (0,1):
                    old,newhand=line[chef+2],new[chef+2]
                    target=brigade24.face(line[chef])
                    r[chef*6]+=int(old!=newhand and old==3 and target in k.pots)
                    r[chef*6+1]+=int(old!=newhand and old==9 and target==17)
                    r[chef*6+2]+=int(old!=newhand and old==3 and target in k.counters)
                    r[chef*6+3]+=int(old!=newhand and newhand==3 and target in k.counters)
                    r[chef*6+4]+=int(old!=newhand and newhand==5)
                    r[chef*6+5]+=int(line[chef]//4==new[chef]//4)
                r[12]+=int(k.moves[s][u]//4!=new[0]//4)
                r[13]+=d
                r[14]+=int(s==new[0]and u==4 and line[4]==new[4])
                r[15]+=int(p in(13,22,31,40)and q in(13,22,31,40))
                r[16]+=int(h==5 and 0<min(pots)<=20)
                if d and not r[17]:r[17]=t+1
                if h!=new[2]or t==399:
                    length=t-start+1
                    if length>=27:
                        rec=tr[start:t+1]
                        ((cell,hand),count)=Counter((x[1]//4,x[3])for x in rec).most_common(1)[0]
                        label=(h,cell if count>=length*.57 else -1,hand)
                        blocks[label]+=length
                        stalls+=length;frozen+=count
                        r[18]+=length
                        large.append((length,n,j,start,label,tuple(rec[0][4]),tuple(tuple(p)for p in rec[0][5]),
                                      Counter(x[0]//4 for x in rec).most_common(2)))
                    start=t+1
            if not r[17]:r[17]=401
        print(n,round(float(np.mean(data['orders'])),3),'zero',data['orders'].count(0),'feeds/sales/transfers vs peer',
              stats.mean(0).round(2)[[0,1,2,6,7,8]].tolist(),'collision/wait/cook/first/jam',
              stats.mean(0).round(1)[[12,14,16,17,18]].tolist(),flush=True)
        if verbose:
            for z in sorted(large,reverse=True)[:3]:print(' ',z)
        alljams+=large
        aggregate.append(stats)
    print('total',np.vstack(aggregate).mean(0).round(3).tolist())
    for z in sorted(alljams,reverse=True)[:10]:print(*z)
    print('obstructions',blocks.most_common(15))
if __name__=='__main__':
    diagnose(sys.argv[1],sys.argv[2],tuple(n for g in sys.argv[3:]for n in SETS.get(g,(g,))),len(sys.argv[3:])==1 and sys.argv[3]not in SETS)

