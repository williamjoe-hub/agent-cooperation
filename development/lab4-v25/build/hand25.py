"""Compare observed kitchen throughput and handoff behavior before replacing a reliable convention."""
from sprout25 import Pass,load
from terrace25 import Long
from track25 import entry,override
from rail25 import select
def signal(e,w,a,z,t,short,kind):
    i=e.role
    l=a.side
    if getattr(a,'lock',False):return True
    if t<4:return False
    pot=w.stats[0][2]+w.stats[1][2]
    plate=w.stats[0][3]+w.stats[1][3]
    served=w.stats[0][4]+w.stats[1][4]
    accepted=pot+plate
    loops=w.stats[1][5]+w.stats[1][6]+w.stats[1][7] if l else w.stats[1][9]
    s=(t-6)-accepted*(6.9 if short else 13.2)
    lag=(t-21)-served*(29.8 if short else 55.9)
    suspect=min(w.bad)
    err=suspect/(t+4.)
    ordinary=w.strong(6)
    if kind==1:return w.other(7) or w.pause>=18 or w.dry>(36 if short else 43)
    low=w.dry>=(25 if short else 35)or w.pause>=12
    if ordinary and not low and not loops:return False
    if kind==2:
        risky=(loops>=1 or err>.275 and t>=12 or low or lag>=(23 if short else 49)or s>=(14 if short else 23))
    elif kind==3:
        risky=(loops>=2 or low or (lag>=(32 if short else 61)and s>=(11 if short else 17))or (t>15 and err>.36))
    elif kind==4:
        risky=(loops>=1 or w.pause>=8 or w.dry>=(18 if short else 28)
              or (t>9 and err>.27 and (short or l))or (t>15 and err>.46)
              or (lag>=(23 if short else 44) and s>=(8 if short else 16)))
    elif kind==5:
        risky=(loops>=1 or w.pause>=10 or w.dry>=(23 if short else 32) or
              (t>11 and err>.23 and l)or (t>13 and err>.31 and short)
              or (lag>=(28 if short else 49) and s>=(8 if short else 17)))
    elif kind==6:
        risky=(loops>=1 or w.pause>=9 or w.dry>=(21 if short else 34)or
               (t>=7 and err>.27 and l) or (t>=16 and err>.31 and short)
               or (lag>=(25 if short else 45) and s>=(9 if short else 19)))
    else:risky=low or loops>=1
    if risky:a.lock=True
    return risky
def select_action(e,w,z,t,short,path,rail,mode):
    if not hasattr(e,'cargo25'):e.cargo25=(Pass if short else Long)(e.k,z,e.role)
    x=e.cargo25
    if t:x.note(z,w.last,t)
    if e.active:return
    if signal(e,w,x,z,t,short,mode%10):
        u=x.take(z,t,load(path),w,(mode//10)%10)
        return w.sent(e,override(e,u),3 if short else 4)
    x.pick=-1
    if rail is not None and bool(x.side)!=short:
        u=select(e,w,z,(mode//100)%10,rail)
        if u is not None:return w.sent(e,override(e,u),1)
def trial(e,o,old,version,more):
    from pathlib import Path
    home=Path(__file__).resolve().parent
    m=e.surface24
    assert m in (2,8),m
    w,z=entry(e,o)
    path=home/'act'/more[0]/('net'+more[1]+'.npz')
    rail=(home/'rail'/more[2]/f'm{m}.npz')if len(more)>2 else None
    u=select_action(e,w,z,o['step'],m==2,path,rail,version)
    return u if u is not None else w.sent(e,old(e,o),0)
