"""Help a partner who is carrying a meal in circles. Remove distracting work and re-stage deliveries."""
from option25 import paths
from rescue27 import send
from dynamics import encode
def action(a,z,t,mode):
    i=a.i;k=a.k
    if mode<=0 or not a.side or z[3-i]!=9 or a.hold[1]<10:return
    u=z[2+i];s=z[i];w=z[1-i]
    if a.hold[1]<12 and min(paths(k,w)[c].d for c in k.goals)<=3:return
    p=paths(k,s);b=paths(k,w)
    stock=dict(z[5])
    share=[c for c,x in z[5]if c in k.bridge and x in (3,5)]
    own=[c for c in a.private if c in p and c not in stock]
    tick=a.hold[1]-10
    if mode in (1,2,3,4):
        # Return surplus items to the supply room to clear the pass.
        if u>1:
            if mode==3 and u==5:return 4
            if mode==4 and u==3:return 4
            if own:return min((p[c].d,c,p[c].first) for c in own)[2]
        elif share:
            return min((p[c].d+7*(mode==1 and stock[c]!=3 or mode==2 and stock[c]==3),c,p[c].first)for c in share)[2]
        elif mode==3:return p[k.plates[0]].first
        elif mode==4:return p[k.onions[0]].first
        return 4
    if mode in (5,6,7,8):
        held=5 if mode==5 or mode>=7 and (((tick//15)%2)^int(mode==8)) else 3
        if held==u:return 4
        if u==1:
            options=[k.plates[0]if held==5 else k.onions[0]]
            options.extend(c for c,w in z[5]if w==held and c in p)
        else:options=own or [c for c in k.bridge if c not in stock]
        if options:return min((p[c].d,c,p[c].first)for c in options)[2]
        return 4
    if mode in (9,10,11,12):
        if u==1:
            if len(share)>=min(len(k.bridge),3 if mode<11 else 6):
                return min((p[c].d,c,p[c].first)for c in share)[2]
            return p[(k.plates if mode%2 else k.onions)[0]].first
        empty=[c for c in k.bridge if c not in stock]
        if empty:return min((p[c].d+b[c].d,c,p[c].first)for c in empty)[2]
    return 4
def relief(e,o,u,mode):
    if e.active or not hasattr(e,'bay26')or e.track25.strong(5):return u
    a=e.bay26
    c=action(a,a.previous,o['step'],mode)
    if c is not None and u!=c:
        a.pick=-1
        e.portage_hit=True
        return send(e,c)
    return u

