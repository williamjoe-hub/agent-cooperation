from pub22 import *
from functools import lru_cache
from itertools import zip_longest,combinations
DIRECTIONS=(-k.w,k.w,1,-1)
def token(path,st):
    s=st
    out=[]
    for a,b in path:
        v,d=step(k,s,a,b)
        for i,r in enumerate((a,b)):
            if r!=5 or s[i+2]==v[i+2]:continue
            cell=s[i]//4+DIRECTIONS[s[i]%4]
            tip=20 if cell in k.pots and s[2+i]==3 and s[4][k.pots.index(cell)]==21 else -1 if s[2+i]==5 and cell in k.pots else 0
            out.append((i,cell,s[i],tip))
        s=v
    return tuple(out)
@lru_cache(128)
def shortest(u,v):
    d=distance(k,v)
    seq=[]
    while u!=v:
        a=next(i for i,x in enumerate(k.moves[u][:4]) if d[x]==d[u]-1)
        seq.append(a)
        u=k.moves[u][a]
    return tuple(seq)+(5,)
def emit(tokens,st=z):
    stacks=[[],[]]
    poses=list(st[:2])
    ready={};used={}
    for i,cell,t,tip in tokens:
        w=shortest(poses[i],t)
        pos=stacks[i]
        q,r=used.get(cell,(0,0))
        tick=max(len(pos)+len(w)-1,q+int(r>i))
        if tip<0:tick=max(tick,ready[cell])
        elif tip:ready[cell]=tick+tip
        used[cell]=tick,i
        pos.extend(w[:-1]);pos.extend([4]*(tick-len(pos)));pos.append(5)
        poses[i]=t
    return tuple(zip_longest(*stacks,fillvalue=4))[:-22]+c[-22:]
def mutations(tokens):
    book={}
    pairs=[]
    for j,(i,s,t,tip) in enumerate(tokens):
        if s not in (12,21,30,14,23,39,41):continue
        if s in book:
            pairs.append((book.pop(s),j,s))
        else:book[s]=j
    for j,l,s in pairs:
        for c1 in ((12,21,30,39) if s in (12,21,30,39) else (14,23,41)):
            if c1==s:continue
            a=list(tokens)
            for n in (j,l):
                i,_,t,p=tokens[n]
                a[n]=i,c1,t+4*(c1-s),p
            yield tuple(a)
    for (j,l,s),(j2,l2,s2) in combinations(pairs,2):
        if abs(j2-j)>14 or s==s2 or s%9!=s2%9:continue
        for indices in ((j,j2),(l,l2),(j,j2,l,l2)):
            a=list(tokens)
            for n in indices:
                i,ss,t,p=tokens[n]
                c1=s if ss==s2 else s2
                a[n]=i,c1,t+4*(c1-ss),p
            yield tuple(a)
def valid(path,tokens):
    r=replay(z,path)
    return r[-1][-1]==13
if __name__=='__main__':
    t=token(c,z);q=emit(t)
    print(len(t),len(q),valid(q,t))
    r=replay(z,q)
    for i,((a,b),(s,n)) in enumerate(zip(q,r)):
        if (k.moves[s[0]][a],k.moves[s[1]][b])!=r[i+1][0][:2]:print('collision',i,s,a,b);break
    scores=Counter(); good=[]
    for u in mutations(t):
        v=emit(u)
        if len(v)>390:continue
        ok=valid(v,u)
        scores[len(v),ok]+=1
        if ok:good.append((len(v),v))
    print(scores)
    if good:(D/'win.pkl').write_bytes(pickle.dumps(min(good)))
