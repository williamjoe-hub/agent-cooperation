"""Select a response once the current partner has shown enough of their preferred routine."""
from arrival25 import Arrival,bank
from forkact25 import choose,update
from sprout25 import load
from track25 import entry,override
from outlet25 import final
from rail25 import select

def outcome(a,w,t,short,version):
    l=a.side
    pot=w.stats[0][2]+w.stats[1][2]
    plate=w.stats[0][3]+w.stats[1][3]
    served=w.stats[0][4]+w.stats[1][4]
    loops=sum(w.stats[1][5:8]) if l else w.stats[1][9]
    delta=(t-6)-(pot+plate)*(6.9 if short else 13.2)
    lag=(t-21)-served*(29.8 if short else 55.9)
    err=min(w.bad)/(t+4.)
    if t<5:return False
    lost=w.dry>=(23 if short else 33)or w.pause>=11
    if w.strong(6) and not lost and not loops:return False
    if loops or lost:return True
    if lag>=(28 if short else 49) and delta>=(8 if short else 17):return True
    if t>=15 and err>.35 and short and (not served or delta>=2):return True
    if not short and not l:return t>=50 and err>.37 and delta>=10
    return t>=10 and err>(.245 if l else .33) and (t<47 or delta>=1)
def relay(e,m,z,t,a,w,weights,rail,version):
    short=m==2
    if not getattr(a,'policy',None):
        if outcome(a,w,t,short,version):
            a.policy=('birch2100' if a.side else 'birch1800')if short else 'span1920'
            a.first=t
        elif t>=10 and t in (10,15,22,31,46,72)and a.side and min(w.bad)>1:
            b=a.guess.vote(e.k,z,e.role,t,m,bank(weights('arrival10')))
            if b[2]>.72 and max(b[0],b[1])<.16 and w.other(7):
                a.policy='birch2100' if short else 'span1920'
                a.first=t
    if getattr(a,'policy',None):
        x=choose(a,z,t,load(weights(a.policy)),int(short and a.side))
        return w.sent(e,override(e,x),3 if short else 4)
    if bool(a.side)!=short:
        u=select(e,w,z,1,rail(m))
        if u is not None:return w.sent(e,override(e,u),1)

def assign(m,t,p,w,v,a,z,i,version):
    if t<10 or w.strong(7)or min(w.bad)<max(2,t*.078):return
    p0,bc,warm,pg,raw=p
    conf=warm+pg+raw
    jam=w.pause>7 or w.blocked>=4 or w.dry>=(22 if m in (0,1,3)else 31)
    if p0>.09 and not jam:return
    if version==1:ok=conf>(.87 if t<=15 else .78)
    elif version==2:ok=conf>(.95 if t<=15 else .91)
    else:ok=conf>(.79 if t<=15 else .69)
    if m==0:
        if t>=18 and warm>.72 and conf>.86:return 'deli1440',0
        if t>=31 and (jam or pg>.65 and w.jams>t*.13)and conf>.65:return 'deli1760',1
        if w.pause>=12 or w.dry>=31 and t>42:return 'deli1760',1
    elif m==1:
        if ok and (min(w.bad)>=3 or t>=18):return 'nickel2200',int(pg>.24)
        if t>=36 and jam and conf>.6:return 'nickel2200',1
    elif m==3:
        if ok and (warm+pg>.52 or min(w.bad)>t*.25 or t>=31):return 'arbor1440',0
        if jam and t>=38 and conf>.6:return 'arbor1440',0
    elif m==4:
        if warm>.66 and pg<.14 and ok:return 'loop1920',0
    elif m==5:
        if ok:return ('chess1920',0)if pg>.34 else ('chess1680',0)
    elif m==6:
        if ok and warm+raw>.68 and pg<.23:return ('hazel960',1)if warm>raw else ('hazel2200',0)
        if jam and pg<.25 and conf>.7:return 'hazel960',1
    elif m==7:
        if ok and warm+raw>.62 and pg<.27:
            return ('loft1680',0) if warm>=raw else ('chapel2160',1)
        if jam and conf>.75 and pg<.30:return 'chapel2160',1
def control(e,o,old,weights,rail,version):
    m=e.surface24
    if m is None or m==9:return old(e,o)
    i=e.role
    w,z=entry(e,o);t=o['step']
    a=update(e,w,z,t)
    if not hasattr(a,'guess'):a.guess=Arrival()
    if not getattr(a,'policy',None) and t<=136:a.guess.watch(e.k,z,i,t,w.last)
    if not e.active:
        if m in (2,8):
            x=relay(e,m,z,t,a,w,weights,rail,version)
            if x is not None:return x
        else:
            if not getattr(a,'policy',None) and (t in (12,18,26,38,56,72,88,108,136)
                    or t<136 and (w.pause==11 or w.dry==32)):
                s=a.guess
                if t>=10:
                    p=s.vote(e.k,z,i,t,m,bank(weights('arrival10')))
                    key=assign(m,t,p,w,s,a,z,i,version)
                    if key:
                        a.policy,a.shake=key;a.first=t
            if getattr(a,'policy',None):
                x=choose(a,z,t,load(weights(a.policy)),a.shake)
                return w.sent(e,override(e,x),5)
            if m==7 and w.strong(7):
                u=select(e,w,z,1,rail(m))
                if u is not None:return w.sent(e,override(e,u),1)
    a.pick=-1
    x=old(e,o)
    if m in (0,4):return final(e,w,z,x,2 if m==0 else 1)
    return w.sent(e,x,0)
def trial(e,o,old,version,more):
    from pathlib import Path
    home=Path(__file__).resolve().parent
    def weights(key):
        tag=key.rstrip('0123456789');ep=key[len(tag):]
        return (home/'arrival'/'east' if tag=='arrival' else home/'act'/tag)/('net'+ep+'.npz')
    def rail(m):
        return home/'rail'/'pond'/f'm{m}.npz'
    return control(e,o,old,weights,rail,version)
