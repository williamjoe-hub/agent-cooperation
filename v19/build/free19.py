from drive19 import drive
from flow19 import lookup
def select(e,obs,old,m,extra,r,z):
    k,i=e.k,e.role
    t=obs['step']
    key,model,nets,book=extra
    def keep():
        r.life=0
        return r.sent(old(e,obs))
    def send(b,a):
        if b!=a:
            r.decisions+=1
            e.response.reset_motion()
            e.exchange.clear()
        return r.sent(b)
    if 100<=m<110:
        if r.n<7 or r.stall>=7 or r.repeat>3 or r.freeze>=27 or t>=375:return keep()
        p=r.estimate(model)
        err=r.error()
        if m==100:use=err>.13
        if m==101:use=err>.125 or (err>.07 and p>.4)
        if m==102:use=err>.145 or (r.overdue>=7 and err>.06)
        if m==103:use=err>.12 and r.n>=12
        if m==104:use=err>.13 and (r.n<25 or p>.32)
        if m==105:use=err>.15 or r.overdue>=10
        if not use:return keep()
        v=lookup(k,z,i,book,2)
        if v is None:return keep()
        b,gap,mass,num=v
        if r.repeat>=2 and r.last==b and b!=4:return keep()
        return send(b,old(e,obs))
    if 120<=m<130:
        if r.n<9 or r.error()<.152:return keep()
        p=r.estimate(model)
        if p>=.45+.10*(r.n<22) and r.error()>.215:r.start19=True
        if not getattr(r,'start19',False) or p<.30:return keep()
        if m==120:activate=r.freeze>=14 or r.stall>=6 or r.flat>=34 or r.pause18>=92
        elif m==121:activate=r.flat>=45 or r.pause18>=112 or r.freeze>=33
        elif m==122:activate=r.n>46 and r.items>1 and r.loads<r.n/66 or r.pause18>=111
        elif m==123:activate=r.n>40 and r.items>=1 or r.pause18>=110
        elif m==124:activate=r.pause18>=110 or r.flat>=56
        elif m==125:activate=r.n>22 and r.items>=1 and r.loads==0 or r.pause18>105
        if activate:r.change=True
        if not getattr(r,'change',False):return keep()
        return send(drive(k,z,i,t,r,nets),None)
    if 110<=m<=119:
        if r.n<10 or r.error()<.145 or r.stall>=7 or r.repeat>3 or r.freeze>=27 or t>=375:return keep()
        p=r.estimate(model)
        if p> (.30,.42,.47,.53,.39,.40,.35,.4,.5,.6)[m-110]:return keep()
        if m in (113,114) and r.n<25:return keep()
        v=lookup(k,z,i,book,1)
        if v is None:return keep()
        b,gap,mass,num=v
        if r.repeat>=2 and r.last==b and b!=4:return keep()
        return send(b,old(e,obs))
    if 90<=m<=99:
        if r.n<10 or r.error()<.145 or r.stall>=7 or r.repeat>3 or r.freeze>=27 or t>=375:return keep()
        if model is not None and r.n>=16 and r.estimate(model)>.55 and m>=95:return keep()
        v=lookup(k,z,i,book,1)
        if v is None:return keep()
        b,gap,mass,num=v
        if m%5==1 and num<3:return keep()
        if m%5==2 and gap<.022:return keep()
        if m%5==3 and (num<2 or mass<.86 or gap<.009):return keep()
        if m%5==4 and (num<3 or gap<.012):return keep()
        if r.repeat>=2 and r.last==b and b!=4:return keep()
        return send(b,old(e,obs))
    if 80<=m<=89:
        if r.n<4:return keep()
        err=r.error()
        p=r.estimate(model)
        if m==80:use=r.n>=12
        if m==81:use=r.n>=12 and (err>.088 or z[5])
        if m==82:use=err>.08 or z[5]
        if m==83:use=r.n>=8 and (err>.075 or z[5]) and (r.held>3 or r.n>26)
        if m==84:use=r.n>=9 and (err>.105 or z[5] or r.overdue>=8)
        if m==85:use=r.n>=8 and (err>.10 or z[5] or p>.38)
        if m==86:use=r.n>=9 and (err>.15 or z[5])
        if m==87:use=r.n>=8 and err>.075
        if m==88:use=r.n>=8 and (err>.15 or z[5] or r.overdue>=9)
        if m==89:use=r.n>=10 and err>.135 and p>.23
        if not use or r.stall>=7 or r.repeat>3 or r.freeze>=27 or t>=375:return keep()
        v=lookup(k,z,i,book,2)
        if v is None:return keep()
        b,gap,mass,num=v
        if m in (87,88,89) and num<3:return keep()
        if r.repeat>=2 and r.last==b and b!=4:return keep()
        return send(b,old(e,obs))
    if 60<=m<=69:
        if r.n<8:return keep()
        p=r.estimate(model)
        err=r.error()
        if m==60:use=err>.10 or p>.39
        if m==61:use=p>.34 and err>.14
        if m==62:use=err>.145
        if m==63:use=err>.16 and p>.28
        if m==64:use=r.overdue>5 or r.stall>=3 or r.repeat>=2 or p>.42
        if m==65:use=err>.14 or r.overdue>9
        if m==66:use=err>.16 and (p>.38 or r.overdue>=7)
        if m==67:use=r.overdue>=12 or (r.n>18 and r.held>=18)
        if m==68:use=p>.36 and err>.18
        if m==69:use=err>.145 and (p>.41 or r.overdue>=14)
        if not use or r.stall>=7 or r.repeat>3 or r.freeze>=27 or t>=375:return keep()
        v=lookup(k,z,i,book,2)
        if v is None:return keep()
        b,gap,mass,num=v
        if m in (63,65,68)and num<3:return keep()
        if m==69 and (mass<.85 or gap<.02):return keep()
        if r.repeat>=2 and r.last==b and b!=4:return keep()
        return send(b,old(e,obs))
    if m<80:
        a=old(e,obs)
        if r.n<10 or r.error()<.155 or t>=380 or r.freeze>=29 or r.repeat>=5:
            r.life=0
            return r.sent(a)
        b=drive(k,z,i,t,r,nets,(1.2,2.,3.,4.,5.,6.,7.,.8,2.8,5.)[m-70],a)
        return send(b,a)
    return keep()






