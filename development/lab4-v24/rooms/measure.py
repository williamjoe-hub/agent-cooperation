from rapid import *
from collections import Counter
from robust import journeys
from brigade24 import face

def sample(k,tr):
    cur=0;waste=0;stats=Counter()
    for t,(s,b,h,g,ps,it,u,v,n,c,*r) in enumerate(tr[:-1]):
        p=s//4;q=b//4;
        nxt,mate,H,G,P,I,*_=tr[t+1]
        if h!=H:
            cell=face(s);tag={9:'onion',6:'far',32:'near',61:'plate',17:'serve'}.get(cell,'stock')
            if cell in (6,32)and h==5:tag='soup'
            stats[tag]+=1
            ideal=k.dist[cell][tr[cur][0]] if cell in k.dist else 0
            stats[tag+'w']+=max(0,t+1-cur-ideal)
            cur=t+1
        if g!=G:
            cell=face(b);tag={9:'Onion',6:'Far',32:'Near',61:'Plate',17:'Serve'}.get(cell,'Stock')
            if cell in(6,32)and g==5:tag='Soup'
            stats[tag]+=1
        if q==mate//4:stats['hold']+=1
        if p==nxt//4:stats['still']+=1
        if p==nxt//4 and k.moves[s][u]//4!=p:stats['jam']+=1
        if p==nxt//4 and q==mate//4:stats['stop']+=1
        if u==4:stats['wait']+=1
        if any(c in (12,21,30,39)for c,_ in it):stats['packed']+=1
        if q%9==4:stats['aisle']+=1
        if q%9>=5:stats['right']+=1
        if g==3:stats['cargo']+=1
        if min(ps)==0:stats['ripe']+=1
        if min(ps)<=20:stats['hot']+=1
        if not t:stats['n']+=1
    stats['unused']+=400-cur
    return stats
def main(tag,mode):
    k=kitchen(initial(public()[9],1))
    names=WARM
    keys='onion near far stock plate soup serve Onion Near Far Stock Plate Soup Serve'.split()
    keys2='onionw nearw farw stockw platew soupw servew jam stop wait packed aisle right cargo ripe hot unused'.split()
    print(' '.join(keys));print(' '.join(keys2))
    for name in names:
        out=Counter()
        for i in (0,1):
            f=D/tag/(name+'-'+mode+f'.t{i}.json')
            if not f.exists():continue
            for tr in read(f):out.update(sample(k,tr))
        if out['n']:
            print(name,' '.join(str(round(out[x]/out['n'],1))for x in keys))
            print('        ',' '.join(str(round(out[x]/out['n'],1))for x in keys2))
if __name__=='__main__':main(*sys.argv[1:])

