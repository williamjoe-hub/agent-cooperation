"""Preference for the established route while either cook is contributing."""
from rescue18 import noisy
from tasks18 import choose
import play17
def rescue(e,obs,r,k,z,i,t,m,nets,old):
    narrow=e.config17 and e.config17[0]==42
    ring=e.config17 and e.config17[0]==39
    if narrow and m in (92,94,96,98):
        a=play17.act(e,obs,type(e).v16act)
    else:a=old(e,obs)
    if r.n<12 or r.error()<.165:
        r.life=0;return r.sent(a)
    if not hasattr(r,"end18"):r.end18=0
    # Estimate low productivity from actually completed deliveries and worker events.
    stalls=r.flat>=19 or r.freeze>=24 or r.overdue>=24 or r.repeat>=4 or r.stall>=7 or r.held>=30
    slow=r.since16>=48 or r.pause18>=(88 if narrow else 58)
    critical=r.flat>=32 or r.overdue>=32 or r.freeze>=30 or r.repeat>=7 or r.held>=40
    if m<=92:
        if critical:r.end18=t+22
    elif m<=94:
        if stalls or slow:r.end18=t+28
    elif m<=96:
        if r.n>=35 and (r.items<r.n*.105 or r.tasks<r.n*.036) or r.pause18>=(98 if narrow else 62):r.end18=t+42
    elif m<=98:
        if slow and (stalls or critical) or r.flat>=35:r.end18=t+41
    else:
        if r.error()>=.43 or r.since16>=58 or critical:r.end18=t+35
    if r.end18<t and not r.life:return r.sent(a)
    if narrow or ring:
        b=noisy(r,k,z,i,t,nets,14 if narrow else 16,a)
        r.life=min(5,r.life)
    else:
        if t>=380 or r.freeze>=26 or r.repeat>=5 or r.stall>=7:
            r.life=0
            return r.sent(a)
        b=choose(r,k,z,i,t,nets,5,a)
    if b!=a:
        r.decisions+=1
        e.response.reset_motion();e.exchange.clear()
    return r.sent(b)
