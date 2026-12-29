"""Development-only inventory and station access stalls. No evaluation-only partners."""
from observe import *
from collections import Counter
def scan(seq):
    i=0;deliveries=[];actions=Counter();stalled=[]
    for j,row in enumerate(seq):
        if row[8]:deliveries.append(j)
        if row[6]==5 or row[7]==5:
            for agent in (0,1):
                if row[6+agent]!=5:continue
                if j+1>=len(seq)or row[2+agent]==seq[j+1][2+agent]:continue
                s=row[agent];cell=s//4+(-9,9,1,-1)[s%4]
                actions[agent,cell,row[2+agent]]+=1
        if j==len(seq)-1 or seq[j+1][2]!=seq[i][2]:
            if j-i>=25:
                slots=Counter((q//4,g)for s,q,h,g,*_in in seq[i:j+1])
                spots=Counter(s//4 for s,*_ in seq[i:j+1])
                links=Counter((s//4,q//4)for s,q,*_ in seq[i:j+1])
                (station,held),same=slots.most_common(1)[0]
                def top(x):return '/'.join(str(k)+':'+str(n)for k,n in x.most_common(3))
                culprit=station if same/(j-i+1)>.56 else -2
                case=[i,j-i+1,seq[i][2],seq[i][4],seq[i][5],culprit,held,top(slots),top(spots)]
                stalled.append(case)
            i=j+1
    ls,rs=0,0;fed,cup,solo=0,0,0
    for (i,c,h),n in actions.items():
        if c in(6,32)and h==3:
            if i:fed+=n
            else:solo+=n
        if c==17 and h==9:
            if i:rs+=n
            else:ls+=n
        if c==61 and i:cup+=n
    return len(deliveries),deliveries[0]if deliveries else 400,ls,rs,solo,fed,cup,stalled
def inspect(tag,mode,names,top=5):
    all_stalls=[]
    for name in names:
        assert name in WARM+MOSAIC+RULE+BC+OYSTER
        records=[]
        for i in (0,1):
            f=D/tag/(name+'-'+mode+f'.t{i}.json')
            for j,tr in enumerate(read(f)):
                row=scan(tr)
                records.append(row)
                for stall in row[-1]:
                    all_stalls.append((stall[1],name,i,j,row[0],*stall))
        x=np.array([r[:-1]for r in records]);worst=sorted([st for r in records for st in r[-1]],key=lambda x:-x[1])
        print(name,'total',int(x[:,0].sum()),'zero',int((x[:,0]==0).sum()),
              'mean/orders/start/our/his/our_supplies/his_supplies/plates',x.mean(0).round(2).tolist(),
              'stalls',len(worst),sum(s[1]for s in worst),'max',worst[0][:7]if worst else '-')
    c=Counter();num=Counter()
    for st in all_stalls:
        key=st[7],st[10],st[11]
        c[key]+=st[0];num[key]+=1
    print('blocked time',[(k,val,num[k])for k,val in c.most_common(12)])
    for st in sorted(all_stalls,reverse=True)[:top]:
        print(' '.join(map(str,st[:5])),st[5:])
if __name__=='__main__':
    tags=dict(warm=WARM,mosaic=MOSAIC,all=WARM+MOSAIC,bc=BC,oyster=OYSTER)
    inspect(sys.argv[1],sys.argv[2],tags[sys.argv[3]],int(sys.argv[4])if len(sys.argv)>4 else 6)

