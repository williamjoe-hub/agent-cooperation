"""Count possible time savings using a different approach to a filling or plated pot."""
from harvestgap30 import *
def analyze(a):
    budget(a.guard)
    totals=defaultdict(Counter)
    for pool in a.pool:
        for f,d,k,batch in trials(a.tag,pool,a.maps,a.group):
            if len(k.pots)<2:continue
            label=f"{d['m']}" if pool=='chalk'else d['family']
            label=label+'_'+('rule' if d['group']=='rule'else 'learn')
            stats=totals[label]
            for i,group in enumerate(batch):
                for row in group:
                    stats['games']+=1
                    current=0;best=0;oppo=0;benefit=0
                    for t in range(399):
                        if row[t,18]:continue
                        if row[t,2]!=5:current=t+1;continue
                        if row[t,8]!=9:continue
                        p=int(row[t,16])
                        if p not in k.pots:continue
                        n=k.pots.index(p)
                        start=row[current];s=int(start[0])
                        best=min(max(d0,int(start[4+n])+1)+home(k,pose,0)[0]for d0,f0,pose in legs(k,s,0)[p])
                        real=t-current+1+home(k,int(row[t,0]),0)[0]
                        if start[4+n]>20:stats['early']+=1;continue
                        naive=legs(k,s,0)[p][0]
                        default=max(naive[0],int(start[4+n])+1)+home(k,naive[2],0)[0]
                        stats['potential']+=max(0,min(real,default)-best)
                        stats['delay']+=max(0,real-default)
                        stats['trips']+=1
                        stats['save']+=int(min(real,default)>best)
    for key,stat in sorted(totals.items()):print(key,dict(stat),'avg',round(float(stat['potential'])/stat['games'],2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('pool',nargs='+')
    p.add_argument('--maps',type=int,nargs='+');p.add_argument('--group',nargs='+');p.add_argument('--guard',type=int,default=2100)
    analyze(p.parse_args())

