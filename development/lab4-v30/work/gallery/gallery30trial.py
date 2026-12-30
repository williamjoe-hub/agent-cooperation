"""Diagnostic implementation for candidate task choices at a new stock boundary.
Only observation-derived role and timing information may be consulted.
"""
from dynamics import encode
from rescue27 import send
CODES=()
PREFERENCE=(0,6789,6879,7689,7869,8679,8769,8967,7968,9687,9876,6978,9768)
def choose(a,z,t,opt,mask,cfg):
    i=a.i; j=i^1;s=z[i]//4;q=z[j]//4;level=z[4][1];hand=z[i+2];mate=z[3-i]
    if hand not in (1,3):return opt
    wall=(12,21,30,39);stock=dict(z[5]);count=sum(stock.get(c)==3 for c in wall)
    me,other=a.total[0][4],a.total[1][4]
    code,g=cfg%100,cfg//100%100
    if g==1 and not(level<=20 and mate==5):return opt
    if g==2 and not(level<=20 or mate==9):return opt
    if g==3 and not other:return opt
    if g==4 and other:return opt
    if g==5 and not me:return opt
    if g==6 and t<220:return opt
    if g==7 and t>=220:return opt
    if g==8 and mate!=1:return opt
    if g==9 and mate!=3:return opt
    if g==10 and mate!=5:return opt
    if g==11 and mate not in(5,9):return opt
    if g==12 and q%9<6:return opt
    if g==13 and q%9>4:return opt
    if g==14 and level!=23:return opt
    if g==15 and not(level<=20 and mate==1):return opt
    if g==16 and other>me:return opt
    if g==17 and other<=me:return opt
    if g==18 and a.still[1]<2:return opt
    if g==19 and a.still[1]>=2:return opt
    if g==20 and sum(row[1][0] for row in a.onpot)<3:return opt
    def legal(u):
        if not mask:mask.extend(a.features(z,t)[1])
        return u<len(mask) and mask[u]>-40
    if 0<code<=12 and hand==3 and s==10 and 6<=opt<=9 and count<=1:
        for k in map(int,str(PREFERENCE[code])):
            if wall[k-6] not in stock and legal(k):return k
    if 13<=code<=24 and hand==1 and s==31 and 6<=opt<=9:
        for k in map(int,str(PREFERENCE[code-12])):
            if stock.get(wall[k-6])==3 and legal(k):return k
    if hand==3 and s==10:
        shelf=6<=opt<=9
        if 25<=code<=28 and shelf and count>=code-25 and legal(4):return 4
        if 29<=code<=31 and shelf and count>=code-29 and legal(19):return 19
        if 32<=code<=34 and not shelf and count<code-31:
            for k in (8,7,6):
                if wall[k-6] not in stock and legal(k):return k
        if 35<=code<=37 and not shelf and count<code-34:
            for k in (6,7,8):
                if wall[k-6] not in stock and legal(k):return k
    if code==38 and opt==2 and level<=20 and s==31 and legal(0):return 0
    if code==39 and opt==0 and level<=20 and s==31 and legal(2):return 2
    if code==40 and opt==2 and level<=20 and legal(0):return 0
    if code==41 and opt==0 and level<=20 and legal(2):return 2
    if code==42 and opt==3 and legal(4):return 4
    if code==43 and opt==3 and legal(19):return 19
    if hand==1 and s==31 and 6<=opt<=9:
        if (code==44 and level==21 or code==45 and level<=20 or code==46 and level==22) and legal(0):return 0
    if code==47 and opt==0 and s==31 and count>0 and level>20 and stock.get(30)==3 and legal(8):return 8
    if code==48 and opt==3 and s%9<=4 and legal(4):return 4
    if code==49 and opt==3 and s%9<=4 and legal(19):return 19
    if code==50 and hand==3 and s==10 and opt==3 and legal(19):return 19
    if 51<=code<=55 and hand==3 and s==10 and level<=20 and count>=2 and 6<=opt<=9 and level<=(code-51)*4 and legal(19):return 19
    return opt
def act(e,o,old):
    u=int(old(e,o));t=o['step']
    if e.surface24!=9 or e.active or t>=375:return u
    f=getattr(e,'forecast26',None)
    if not getattr(f,'keep',False):return u
    a=f.probe
    if getattr(a,'tick',-1)!=t:return u
    z=encode(e.k,o)
    prev=a.pick;mask=[]
    for cfg in CODES:
        other=choose(a,z,t,prev,mask,cfg)
        if other!=prev:break
    else:return u
    a.pick=other
    v=a.move(z,t)
    if v<0:v=4
    if v!=u:
        send(e,v)
        f.w.last=int(v)
    return int(v)
def install(submission,args):
    global CODES
    CODES=tuple(map(int,args))
    old=submission.Episode.act
    submission.Episode.act=lambda e,o:act(e,o,old)

