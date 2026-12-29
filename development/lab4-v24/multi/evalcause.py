from evalfree import *
orig=active24.decide
def d(e,r,p):
 mode=type(e).mode
 if mode==7 and r.clan==2:return
 if mode==8 and r.clan==2 and r.n<65:return
 if mode==9 and r.clan==2 and (p[6]>.2 or max(e.room_like24.cum[3:])/max(1,e.room_like24.n)<-.72):return
 if mode==2 and r.n<17:return
 if mode==3 and r.n<30:return
 if mode==4 and r.n<50 and p[6]>.35:return
 if mode==5 and r.n<35 and min(r.mistake)<4:return
 if mode==6 and r.n<22 and sum(p[3:6])<.6:return
 return orig(e,r,p)
active24.decide=d
basefn=choose
def choose(e,o,old):
 state=[]
 def save(e,o):
  a=old(e,o);state.append(a);return a
 u=basefn(e,o,save)
 r=e.room_r24;t=e.room_like24
 e.tag24=[bool(state),r.n,round(r.error(),2),r.clan,[round(p,2)for p in e.sense24.prob],d(e,r,e.sense24.prob),[round(x/max(t.n,1),2)for x in t.cum],r.loads]
 return u

