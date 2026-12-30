"""Attribute time in dev trajectories to unavoidable waiting and opportunities."""
from setup30 import *
from collections import defaultdict,Counter
import argparse
def traces(base,m):
    for group in ('chalk','stove','rust'):
        for f in sorted((HOME/'studies'/group/base).glob(f'{m}-*.npz')):
            d=read(f.with_suffix('.json'))
            if d['name'].startswith(('live64','live65','live66','live67','live70')): continue
            label=d['group']if group=='chalk'else group
            x=np.load(f)['tr']
            yield label,d['name'],x.reshape(-1,400,24).astype(int)
def scan(m,tag):
    raw=defaultdict(list)
    for group,name,x in traces(tag,m):raw[group].append(x)
    if not raw:return
    print(m,'n     avg  assist(meal parts) u vs mate   (turns/pair) collide_hold  stuck  largest downtime wall')
    geo=public()[m]['grid'];w=len(geo[0])
    floor=np.array([q==' 'for row in geo for q in row]);dr=np.array([-w,w,1,-1,0,0])
    for group,tracks in raw.items():
        x=np.vstack(tracks)
        facts=[]
        for i in (0,1):
            s=x[:,:,i]//4
            h=x[:,:,i+2];a=x[:,:,i+6];z=x[:,:,i+8]
            dst=s+dr[a]
            collision=floor[dst]&(dst!=s)&(dst!=np.roll(s,-1,axis=1));collision[:,-1]=0
            idle=(x[:,1:,i]==x[:,:-1,i])&(h[:,1:]==h[:,:-1])
            where=s[:,1:][idle]
            bringonion=(h==3)&(z==1)
            bringplate=(h==5)&(z==9)
            serve=(h==9)&(z==1)
            took=(h==1)&(z==3)
            facts.extend([bringonion.sum()/len(s),bringplate.sum()/len(s),serve.sum()/len(s),took.sum()/len(s),collision.sum()/len(s),idle.sum()/len(s)])
            if i==1:worst=Counter(where).most_common(2)
        print(group,len(x),round(float(x[:,:,10].sum()/len(x)),3),np.round(facts,1).tolist(),[(int(k),round(v/len(x),1))for k,v in worst])
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('tag');a.add_argument('m',type=int,nargs='+')
    cfg=a.parse_args()
    for m in cfg.m:scan(m,cfg.tag)

