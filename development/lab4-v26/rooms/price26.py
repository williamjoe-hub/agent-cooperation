from b26 import *
from ledger26 import normalize
from functools import lru_cache
from tureen24 import book,state_key,lookup
from galley26 import Galley
from sprout25 import load
from track25 import Track
from quickrule import Rule
from probe26 import get,path
class Table:
    def __init__(self,folder='prior'):
        self.new=folder.startswith('bistro');self.legacy=folder=='prior'
        if self.legacy:self.keys=book()
        else:
            self.keys={}
            for name in ('cool','bring','soft'):
                for ext,suffix in (('data',''),('end','_finish')):
                    p=W/'act'/folder/(name+'.'+ext)
                    if not p.exists():continue
                    r=np.fromfile(p,'u8,u4,u4')
                    self.keys[name+suffix]=(r['f0'].copy(),r['f1'].astype('u1'))
    def val(self,name,code):
        a=self.keys.get(name)
        if a is None:return
        if self.legacy:return lookup(a,code)
        z,v=a;j=z.searchsorted(np.uint64(code))
        if j<len(z)and int(z[j])==code:return int(v[j])
    def use(self,name,code,rem):
        if code is None:return
        if rem<=126 and code<(1<<56):
            x=self.val(name+'_finish',code|(rem<<56))
            if x is not None:return x
        return self.val(name,code)
def trial(peer,network,card,at,gate=0,personal=False,seed='dev'):
    base=get('base',9,peer,seed);doc=read(path('base',9,peer,seed));starts=doc['seeds'];n=len(starts)
    k=kitchen(initial(public()[9],18));totals=[];miss=0;count=0;backup=0
    for i in (0,1):
        obs=[initial(public()[9],s)for s in starts]
        for o in obs[1::2]:o['players'].reverse()
        z=[encode(k,o)for o in obs];score=np.zeros(n,int)
        other=Rule(peer,9,[s+2-i for s in starts],1-i)
        logs=[Track()for s in starts];mem=[Galley(k,x,i)for x in z]
        lock=[False]*n;prior=[4]*n
        for a in mem:a.strong=True
        for t in range(400):
            v=other.act_batch(obs)
            for j,x in enumerate(z):
                w=logs[j];a=mem[j];w.last=prior[j];w.observe(k,x,i,t)
                if t:a.note(x,prior[j],t)
                if not lock[j]and t>=at and not base[i*n+j,max(0,t-1),18]:
                    lock[j]=gate in (0,7) or (gate==1 and min(w.bad)<=.10*t)or(gate==2 and w.strong())
                if lock[j]:
                    count+=1
                    style='bring'if w.ll[1]>max(w.ll[0],w.ll[2])+1.25 else 'soft'if personal and w.ll[2]>w.ll[0] else 'cool'
                    if gate==7:style='bring'if peer=='delivery'else'soft'if peer=='patient' and personal else'cool'
                    code=state_key(k,x,i,"cool")
                    def what(label):
                        k0=normalize(k,x,i,code,{'cool':0,'bring':1,'soft':2}[label]) if card.new else code
                        return card.use(label,k0,400-t)
                    u=what(style)
                    if u is None:
                        miss+=1
                        for alt in ('cool','bring','soft'):
                            if alt==style:continue
                            u=what(alt)
                            if u is not None:break
                    if u is None:
                        backup+=1;u=a.pick_task(x,t,network)
                    else:a.pick=-1
                else:
                    r=base[i*n+j,t]
                    assert int(r[7])==int(v[j]),(i,j,t)
                    u=int(r[6])
                y,r=step(k,x,*((v[j],u)if i else(u,v[j])))
                prior[j]=u
                score[j]+=r
                z[j]=y;obs[j]=decode(k,y,t+1)
        totals.extend(score.tolist())
    return np.array(totals),miss,backup,count
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder');parser.add_argument('--at',nargs='+',type=int,default=[2,8,14,20])
    parser.add_argument('--gate',nargs='+',type=int,default=[0]);parser.add_argument('--split',action='store_true')
    args=parser.parse_args()
    guard(4200);card=Table(args.folder);network=load(W/'act/rune/net1700.npz')
    for at in args.at:
        for gate in args.gate:
            vals=[]
            for teacher in RULES:
                if available()<4200:guard(4200)
                y,miss,bak,count=trial(teacher,network,card,at,gate,args.split)
                vals.append(y.mean())
                print(teacher,at,gate,round(y.mean(),3),round(miss/count,4),round(bak/count,4),y.tolist(),flush=True)
            print('mean',at,gate,round(float(np.mean(vals)),4),flush=True)


