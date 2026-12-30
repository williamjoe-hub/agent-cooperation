"""Recovery when a stationary partner occupies a critical tile or repeats an exchange."""
from dynamics import encode
from option25 import paths
from rescue27 import direct,send

class Block:
    def __init__(self):
        self.z=None
        self.still=self.dry=self.offer=self.stage=self.free=0
        self.count=self.since=self.seen=self.last=self.held=0
        self.hold=False
        self.goal=None
    def observe(self,k,z,i,t):
        prev=self.z;self.z=z
        if prev is None:return
        j=i^1
        here=z[j]//4
        if prev[j]//4==here:
            self.still+=1
            self.offer+=int(prev[2+j]!=z[2+j])
        else:
            self.still=0;self.offer=0
        self.held=self.held+1 if z[j+2]==prev[j+2]else 0
        self.dry+=1
        for r in (0,1):
            if prev[r+2]==z[r+2]:continue
            cell=prev[r]//4+(-k.w,k.w,1,-1)[prev[r]%4]
            if cell in k.pots or cell in k.goals:
                self.dry=0
                if cell in k.goals:self.count+=1
                self.hold=False;self.free=self.stage=0
        if self.hold and self.still==0:
            self.hold=False;self.stage=self.free=0
    def blocked(self,k,z,i,t,style):
        s,q=z[i],z[1-i];h=z[i+2];w=q//4
        delay=(19,13,12,15,31,25)[style]
        if min(self.still,self.dry)<delay or (self.count and self.dry<44):return
        if self.dry<=25 and (h==9 or z[3-i]==9):return
        # With a plate and a genuinely useful stock item it is still possible to finish.
        cost,move=direct(k,s,h,z[4],z[5],w)
        if cost<999:
            if self.still>21 and self.dry>25:return move
            return
        if not self.hold:self.since=t;self.hold=True;self.stage=0;self.seen=0
        span=t-self.since
        r=paths(k,s,w)
        stock=dict(z[5])
        # If the partner moves, be immediately ready to take the vacant station.
        wait=span%36
        if style==1 and wait<19 or style==2 and wait<10 or style==4 and wait<22 or style==0 and wait<6:
            src=k.onions if max(z[4])>20 else k.plates
            u=paths(k,s)
            target=[(u[c].d,u[c].first)for c in src if c in u and c not in r]
            if target:
                a=min(target)[1]
                return 4 if k.moves[s][a]//4==w else a
        if h==1:
            available=[c for c in (k.onions if max(z[4])>20 else k.plates)if c in r]
            if not available:available=[c for c in k.onions+k.plates if c in r]
            if not available:available=[c for c,g in z[5] if c in r]
            if available:return min((r[c].d,r[c].first)for c in available)[1]
        elif h!=9:
            deposit=[]
            for c in k.counters:
                if c not in r or c in stock:continue
                d=k.dist[c][q]
                if style in (0,3):score=5*d+r[c].d
                elif style in (1,4):score=3*r[c].d+d
                else:score=d+r[c].d
                deposit.append((score,c,r[c].first))
            if deposit:return min(deposit)[-1]
        return
    def wall(self,k,z,i,t,style):
        s,q=z[i],z[1-i];h,g=z[i+2],z[3-i]
        d=(18,14,10,22,30,35)[style]
        if self.still<d or self.dry<d+4:return
        if self.count>=1 and self.dry<52:return
        w=q//4
        cell=w+(-k.w,k.w,1,-1)[q%4]
        if cell not in k.bridge:return
        if not self.hold:self.since=t;self.hold=True
        span=t-self.since
        r=paths(k,s)
        other=z[3-i];stock=dict(z[5]);item=stock.get(cell,0)
        if not any(c in r for c in k.onions)or cell not in r:return
        # The same object may be handed back repeatedly. Keep the transfer spot clear,
        # then change the offer when the cook stays empty-handed.
        plated=min(z[4])<=13
        desired=5 if plated else 3
        if span>36:
            if style in (0,1,4):desired=5 if ((span-36)//24)%2==0 else 3
            if style in (2,5):desired=5 if ((span-36)//40)%2==0 else 3
        if style==3 and self.offer>=4:desired=3 if item==5 or other==5 else 5
        if h==1:
            if item and (item!=desired or other!=1 or span%18>=13):return r[cell].first
            if item==desired and g==1:return 4
            src=k.onions if desired==3 else k.plates
            if src:return min((r[c].d,r[c].first)for c in src if c in r)[1]
        elif h in (3,5):
            if h==desired and not item:
                if g==1 or style in (1,2,3):return r[cell].first
                return 4 if span%16<11 else r[cell].first
            slots=[(r[c].d+(c in k.bridge)*(4 if style<3 else 0),c,r[c].first) for c in k.counters
                if c not in stock and c!=cell and c in r]
            if slots:return min(slots)[-1]
        return

def action(e,o,old,style):
    if not hasattr(e,'crane30'):e.crane30=Block()
    b=e.crane30;t=o['step'];k=e.k;i=e.role;z=encode(k,o)
    b.observe(k,z,i,t)
    move=int(old(e,o))
    if e.active or t<14:return move
    alt=(b.wall if k.bridge else b.blocked)(k,z,i,t,style)
    if alt is None or alt==move:return move
    u=send(e,alt)
    for key in ('order29','turns27','pantry27','aid27','crossing27','player29','journey29','coral27'):
        f=getattr(e,key,None)
        if f is not None:
            if hasattr(f,'w'):f.w.last=u
            if hasattr(f,'last'):f.last=u
            for attr in ('actor','a','probe'):
                a=getattr(f,attr,None)
                if a is not None and hasattr(a,'pick'):a.pick=-1
    return u
