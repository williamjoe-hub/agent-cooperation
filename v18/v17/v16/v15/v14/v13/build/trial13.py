from work13 import *
def attempt(e,z,h,m):
    k,i=e.k,e.role
    if area(k)<0 and (m<80 or 100<=m<112) and not (50<=m<70 and k.bridge):return
    if not hasattr(e,'pilot'):e.pilot=Record()
    r=e.pilot
    r.see(k,z,i)
    if 112<=m<124:
        from work_last import close
        if r.error()>.14:return enact(e,close(r,k,z,i,h,m))
        return
    if 80<=m<90:
        from work_split import split,cells
        if r.n<8 or r.error()<.139 or h<20:return
        rich=min(k.link[cells(k,z[i])[0],p] for p in k.pots)<4
        if rich!=(m>=85):return
        return enact(e,split(r,k,z,i,h,m))
    if h<=25 or r.n<13 or r.error()<.156:return
    if 50<=m<70:
        from work_supply import supply,receiver
        if z[i] in k.feed and m<62 and r.hand<33:
            return enact(e,supply(r,k,z,i,h,m))
        if z[i] not in k.feed and m>=62:
            return enact(e,receiver(r,k,z,i,h,m))
        return
    if m>=130:
        from work_claim import keep
        return enact(e,keep(r,k,z,i,h,m))
    if m>=100:
        from work_safe import plan
        return enact(e,plan(r,k,z,i,h,m))
    if m<=6:
        if m>=4 and r.error()<.36 and r.events>.095*r.n and r.since<37:return
        return enact(e,decide(r,k,z,i,h,m))

    if m<20:
        from work_rescue import swap
        return enact(e,swap(r,k,z,i,h,m))
    if m<30:
        from work_plan import assign
        return enact(e,assign(r,k,z,i,h,m))
    if m<40:
        from work_flow import aisle
        return enact(e,aisle(r,k,z,i,h,m))
    if m<50:
        from work_tunnel import divert
        return enact(e,divert(r,k,z,i,h,m))
    if 70<=m<80:
        from work_invite import run
        return enact(e,run(r,k,z,i,h,m))
    if 90<=m<100:
        from work_invite import run
        from work_rescue import swap
        from work_tunnel import divert
        if k.ring and len(k.floor)==8:
            strong=r.since>=64 and r.jobs[0]+r.jobs[1]<1
            if m==90:return enact(e,run(r,k,z,i,h,71))
            if m==91:return enact(e,run(r,k,z,i,h,73 if strong else 71))
            if m==92:return enact(e,run(r,k,z,i,h,73 if r.since>40 and r.heat<12 else 71))
            return enact(e,run(r,k,z,i,h,73 if r.n%61>43 else 71))
        weak=r.since>45 or r.hand>=22 or r.error()>.42 and r.events<.085*r.n
        if area(k)==1:
            if z[i+2]==9 and r.carry>15 or getattr(r,'door',None):
                via=run(r,k,z,i,h,71)
                if via is not None:return enact(e,via)
            if m==90:return enact(e,swap(r,k,z,i,h,15))
            if m==91 and (weak or r.stack):return enact(e,swap(r,k,z,i,h,12))
            if m==92 and (weak or r.stack):return enact(e,swap(r,k,z,i,h,15))
            return
        if m==90:return enact(e,swap(r,k,z,i,h,12))
        if m==91:return enact(e,divert(r,k,z,i,h,40 if area(k)==3 else 41))
        if m==92:
            if not (weak or r.stack or r.dry>=19):return
            return enact(e,swap(r,k,z,i,h,14))
        if m==93:
            if not (weak or r.stack or r.dry>=22):return
            return enact(e,swap(r,k,z,i,h,12))
