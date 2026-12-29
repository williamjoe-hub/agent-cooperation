"""Produce a compact timeline of a failed cooperative episode for local inspection."""
from arena24 import *
import argparse
def run(m,name,n,mode,side,j,saveit):
    data=read(D/'records/base'/f'{m}_{name}.json')
    kl=kitchen(initial(public()[m],0))
    if mode=='base':
        with np.load(D/'records/base'/f'{m}_{name}.npz')as f:z=f['z']
        rec=np.array(data['orders'])
    else:
        if mode.startswith('test'):
            import run24 as task
            task.truth=int(mode.split('-')[2])
        else:import rescue24 as task
        task.board=m
        task.mode=mode
        task.bank=task.sense24.load(D/'sense24.npz')
        task.books={}
        if mode.startswith('test'):
            task.mode='pure';task.books={task.truth:task.getbook(m,task.truth,mode.split('-')[1])}
        elif mode[0]!='d':
            for g,p in read(D/'mix1.json').get(str(m),{}).items():task.books[int(g)]=task.getbook(m,int(g),p)
        Episode.act=task.ask
        rec,z=bench(m,name,n,data['seed'],True)
        rec=np.array(rec['orders'])
        if saveit:np.savez(D/'features'/f'{m}_{name}_{mode}.npz',z=z)
    print(rec)
    if side<0:side,j=np.unravel_index(rec.argmin(),rec.shape)
    print('role',side,'start',j)
    x=z[side,j].astype(int)
    def desc(a,h):
        s=divmod(a//4,kl.w)
        return f'{s[1]}{s[0]}'+'^v><'[a%4]+'-obs'[[1,3,5,9].index(h)]
    last=-44
    for i,y in enumerate(x):
        chg=not i or (y[2:4]!=x[i-1,2:4]).any()or y[6]!=x[i-1,6]
        if chg or i-last>=8 or i in (397,399):
            last=i
            print('%3d'%i,desc(y[0],y[2]),desc(y[1],y[3]),'%02d %02d'%tuple(y[4:6]),hex(y[6]), ''.join(('+'if row[12]>(x[v-1,12] if v else 0)else' ')+str(row[8])+str(row[9]) for v,row in enumerate(x[i:i+8],i)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('m',type=int);p.add_argument('name');p.add_argument('mode');p.add_argument('--n',type=int,default=1)
    p.add_argument('--side',type=int,default=-1);p.add_argument('--j',type=int,default=0)
    p.add_argument('--save',action='store_true');c=p.parse_args();run(c.m,c.name,c.n,c.mode,c.side,c.j,c.save)

