"""Cooperative policy with learned movement costs and a finite job commitment."""
import numpy as np
from tasks18 import features,walk,shelves,Journal
from dynamics import encode
from functools import lru_cache
def weights(w):
    n=(len(w)-5784)//64
    a,b,c,d,e,f=np.split(w,(64*n,64*n+64,64*n+4160,64*n+4224,64*n+5760))
    return a.reshape(n,64),b,c.reshape(64,64),d,e.reshape(64,24),f
@lru_cache(16384)
def turn(k,s,q,f):
    if f is None:return (0.,)*8
    d=k.dist[f]
    return tuple(-1.5 if u//4==q//4 else -1. if u//4==s//4 else (d[s]-d[u])*.65 for u in k.moves[s][:4])+tuple(k.first[f][q]==l for l in range(4))
def logits(k,z,i,t,r,nets):
    x,bias,dest=features(k,z,i,r,t)
    s,q=z[i],z[1-i]
    a,b,g,c,d,_,share,_=shelves(k,s,q,z[4],z[5])
    parts=[turn(k,s,q,f)for f in (a,b,g,*k.pots,c,d,share)]
    extra=np.asarray(parts,'f').ravel()
    score=0.
    for w,u,v,j,e,f in nets:
        y=x@w[:208]+u
        if len(w)>208:
            # Positional features cover the first 64 cells per cook. Larger
            # generated boards retain the geometric features beyond that range.
            left=w[208+s//4] if s//4<64 else np.float32(0)
            right=w[272+q//4] if q//4<64 else np.float32(0)
            y+=left+right+extra@w[336:]
        score=score+(np.maximum(np.maximum(y,0)@v+j,0)@e+f)[:15]
    return score/len(nets)+bias,bias,dest
def drive(k,z,i,t,r,nets,boost=0.,prior=None,temp=0.,life=6,prevent=True):
    s=z[i]
    if not r.life:
        score,bias,dest=logits(k,z,i,t,r,nets)
        if temp:
            if not hasattr(r,'random'):r.random=np.random.default_rng(82471+31*i+738*s)
            score+=temp*r.random.gumbel(size=len(bias))
        for j,f in enumerate(dest):
            if bias[j]<-90:
                score[j]=-np.inf
                continue
            a=walk(k,s,z[4],j,f)
            if a==prior:score[j]+=boost
            if prevent and (r.repeat>=2 or r.stall>=2) and a==r.last:
                if z[2+i]==5 and 0<min(z[4])<=20 and r.freeze<22:continue
                score[j]-=min(14,1.6*max(r.stall,r.repeat))
        r.job=int(score.argmax());r.cell=dest[r.job]
        r.life=(life if r.job<10 else 1)
    r.life-=1
    return walk(k,s,z[4],r.job,r.cell)


