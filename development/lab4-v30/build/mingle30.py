"""Observation and behavior models for disjoint training cohorts."""
from pierboard30 import *
from cross import routes
from pathlib import Path
STUDENT=D26/'students'
DEST=HOME/'scholars'
AREA=PAD+L*324*L
GEO=AREA+L*(324+2)
NW=81*26*96+96+96*96+96+96*6+6
def local(k,g):
    assert not k.bridge and not k.feed
    pots=tuple(g[3:5])
    assert set(pots)==set(k.pots)
    out=np.zeros(GEO,'i');out[:AREA]=g
    out[346]=int(k.ring);out[347]=int(pots[0]!=k.pots[0])
    out[348:350]=[round(150*k.pot_cost[c]) for c in pots]
    out[350:354]=np.array([1.5*k.pot_cost[c]for c in pots],'d').view('i')
    distance=out[AREA:AREA+324*L].reshape(324,L)
    distance[:]=99|(920<<10)
    for s in k.moves:
        for c,(d,a) in routes(k,s).items():
            if s in k.dist[c]:
                distance[s,c]=k.dist[c][s] | k.first[c][s]<<7 | d<<10 | a<<21
    after=out[AREA+324*L:].reshape(L,2)
    after[:]=99
    for c in k.counters+k.plates:
        for i,p in enumerate(pots):after[c,i]=min(k.link.get((c,p),99),99)
    return out
def library(tag):
    if tag.startswith('stu'):
        i,t=map(int,tag[3:].split('-'));assert i<6 and t in (8,15,24)
        return STUDENT/str(i)/f'net{t}.npz',1,(.025,.057,.03,.046,.037,.02)[i],1.
    assert tag.startswith('tut')
    i=int(tag[3:]);assert 0<=i<12
    path=DEST/str(i)/'agent.npz'
    ref=read(path.parent/'trained.json')
    assert sha(path)==ref['sha']
    cfg=ref['config']
    return path,2+int(cfg['nav']=='distance'),cfg['noise'],cfg['temperature']
def vector(tag,board,m):
    if not tag.startswith(('stu','tut')):
        assert allowed(m,tag)
        a=encode_net(locate(m,tag),board)
        assert len(a)==NW and a[0]<4096
        return a
    path,kind,noise,temp=library(tag)
    flat=np.zeros(NW,'f');flat[:3]=(4096+kind,noise,temp)
    with np.load(path,allow_pickle=False)as p:
        offsets=8
        for k,shape in zip('AaBbCc',[(151,80),(80,),(80,48),(48,),(48,22),(22,)]):
            n=int(np.prod(shape));v=p[k]
            flat[offsets:offsets+n].reshape(shape)[tuple(slice(d)for d in v.shape)]=v
            offsets+=n
    return flat
def students():
    return [f'stu{j}-{t}'for j in range(6)for t in (8,15,24)]+[f'tut{j}'for j in range(12)]
def source(m,name):
    if name.startswith(('tut','stu')):return library(name)[0]
    assert allowed(m,name)
    return locate(m,name)

