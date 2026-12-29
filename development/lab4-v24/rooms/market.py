"""Candidate m9 strategies for paired evaluation."""
from studio import Guard
from sides import Guard as Slalom
import flight24,parcel,porter,lane24,pantry
from culinary import key
from pathlib import Path

def assess(e):
    s=e.sense24;r=e.track24;w=e.record24;t=r.t
    if t<10:return (0,False)
    err=min(s.loss)/t
    p=s.prob[6]
    skills=flight24.profile(e,s,r)
    raw=sum(skills[4:])
    fit=max(r.fit.cum[3:])/max(1,r.fit.n)
    values=w.stat.features()
    warm=values[0]
    scratch=skills[5]>.63 or values[5]>.125 and skills[5]>.31
    strong=err>.19 and raw>.80 and (p>.73 or fit<-1.10 or warm>fit-.23)
    medium=err>.16 and raw>.60 and (p>.50 or fit<-.95 or warm>fit-.18)
    return (2 if strong or err>.45 and fit<-1.0 else 1 if medium else 0,scratch)

def dispatch(e,o,gate,old,book,mode):
    if not hasattr(e,'ward24'):
        e.ward24=Guard() if mode//10%10<8 else Slalom()
        e.ward24.off=0;e.ward24.age0=0
    g=e.ward24;s=e.sense24;r=e.track24;w=e.record24
    g.watch(e.k,s.previous,e.role,s.last)
    if isinstance(g,Slalom):g.off=max(0,g.off-1)
    g.age0+=1
    t=r.t
    pg,scratch=assess(e)
    floor=(16,10,13,16,24,32,16,14,14,20)[mode%10]
    weak=t>=floor and pg>=2 and not scratch
    if mode%10 in (5,6,7)and g.age0>=16 and pg>=1 and not scratch:weak=True
    if mode%10 in (7,8) and w.fed>0 and w.fed>t/41:weak=False
    if mode%10 in (9,) and w.held>0 and w.since<74:weak=False
    u=old(e,o,gate)
    if weak and not gate:
        if (g.touch if isinstance(g,Slalom) else g.reader.hand)>34 and mode%10 in(3,7,8,9):g.off=8
        if g.off==0:
            option=(12,2,22,32,42,17,7,38,18,50)[mode//10%10]
            a=g.plan(e.k,s.previous,e.role,o['remaining'],option)
            if a is not None:u=a
    else:g.plans=None
    if u is not None:e.mark24='preset'if gate else 'solo'
    return u

def respond(e,o,old,prior,prob,normal,book,mode):
    baseline=normal(e,o,old,prior,prob)
    if not hasattr(e,'room_r24'):return baseline
    bc=mode//100
    if bc%2 and e.room_like24.n==0:e.room_like24.models=parcel.extra()
    if assess(e)[0] or e.track24.t<8:return baseline
    label=parcel.decide(e,0)
    est=e.room_like24
    if bc in(2,3,4,5,6,7,8,9):
        r=e.room_r24;s=e.sense24
        n=est.n
        p,q,d=est.cum[3:];top=max(p,q,d)
        if label not in('cool','bring')and n>=6 and r.stall<5 and r.repeat<5 and r.freeze<24:
            if max(est.cum[:3])+1.2<top and min(s.loss)>=2 and top/n>-.99:
                if d>max(p,q)and bc in(2,3,4,5,6,7):label='direct'
                elif bc in(4,5,6,7):
                    if q+.4>max(p,d):label='distance'
                    elif p>=max(q,d):label='pose'
                if bc in(6,7,8,9):
                    a=flight24.profile(e,s,e.track24)
                    if a[3]>.55 and d>=max(p,q)-3:label='direct'
                    elif a[1]>.55 and q>=max(p,d)-3:label='distance'
    if label is None:return baseline
    book=pantry.load(Path(__file__).with_name('banquet24.npz'))
    code=key(e.k,e.sense24.previous,e.role,'rule'if label in ('bring','cool')else label)
    if code is None:return baseline
    action=None
    if code<1<<56 and 0<o['remaining']<=126:
        action=pantry.lookup(book.get(label+'_finish'),code|(o['remaining']<<56))
    if action is None:action=pantry.lookup(book[label],code)
    if action is None:return baseline
    e.response.reset_motion();e.exchange.clear()
    e.room_r24.last=action
    e.mark24=label
    return action
