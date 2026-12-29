"""Obstruction distribution in visible-state rollouts."""
from pathlib import Path
import sys,json,numpy as np
from collections import Counter,defaultdict
D=Path(__file__).resolve().parent
def one(paths):
    rows=[];traffic=Counter();occup=Counter();rest=Counter();actions=Counter();grab=Counter();block=Counter()
    for f in paths:
        for tr in json.loads(f.read_bytes()):
            n=sum(s[8]for s in tr)
            vals=[n];st=[0]*17;took=0;last=0;delays=[]
            for t,x in enumerate(tr[:-1]):
                s,q,h,g,ps,it,u,v,r,tag,*unused=x
                a,b,hh,gg=tr[t+1][:4]
                p=s//4;y=q//4;pp=a//4;yy=b//4
                occup[y]+=1
                if y==yy:rest[y]+=1
                if tag is not None:actions[tag]+=1
                if p==pp and u<4 and p+(-9,9,1,-1)[u] in (y, y+(-9,9,1,-1)[v] if v<4 else y):
                    traffic[(p,y)]+=1
                    block[(tag,p,y)]+=1
                for j,(old,new,position,pose)in enumerate(((h,hh,p,s),(g,gg,y,q))):
                    goal=position+(-9,9,1,-1)[pose%4]
                    if old==new:continue
                    if j==1:grab[old,new,goal]+=1
                    idx=j*7
                    st[idx]+=int(goal==9 and new==3)
                    st[idx+1]+=int(goal in(6,32)and old==3)
                    st[idx+2]+=int(goal not in(6,32)and old==3)
                    st[idx+3]+=int(goal!=9 and new==3)
                    st[idx+4]+=int(goal==17 and old==9)
                    st[idx+5]+=int(new==5)
                    st[idx+6]+=int(new==9)
                st[14]+=int(p==pp)
                st[15]+=int(y==yy)
                st[16]+=int(u==4)
                if h!=hh:
                    delays.append(t-last);last=t
            vals.extend(st);vals+=[max(delays+[400-last])];rows.append(vals)
    a=np.asarray(rows)
    if not len(a):return
    print(len(a),np.round(a.mean(0),2).tolist(),'min',int(a[:,0].min()),'sd',round(float(a[:,0].std()),2))
    print('traffic',traffic.most_common(5),'rest',rest.most_common(5),'tasks',grab.most_common(8),'choice',actions.most_common(7))
def report(tag,mode,*names):
    if not names:names=['pg24_'+str(i)for i in range(11,16)]
    for n in names:
        print(n,end=' ')
        one((D/tag).glob(n+'-'+mode+'.t*.json'))
def show(tag,mode,name,i,j,start=0,end=400,brief=1):
    f=D/tag/(name+'-'+mode+'.t'+str(i)+'.json')
    tr=json.loads(f.read_bytes())[int(j)]
    print(name,mode,i,j,sum(s[8]for s in tr))
    for t in range(int(start),min(400,int(end))):
        s,q,h,g,ps,it,u,v,r,tag,pred,lp=tr[t]
        a,b,hh,gg=tr[min(t+1,399)][:4]
        if int(brief) and h==hh and g==gg and not r:continue
        print(t,s//4,q//4,h,g,ps,it,u,v,r,tag)
if __name__=='__main__':
    if sys.argv[1]=='show':show(*sys.argv[2:])
    else:report(*sys.argv[1:])
