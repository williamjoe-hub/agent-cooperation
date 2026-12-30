"""Development only. Re-simulate the real, per-episode switch time from logged observations."""
import sys
from pathlib import Path
W30=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(W30.parent/'lab4-v29/build'))
from worldscore29 import *
import worldscore29 as geo
import navscore30 as joint
import menuscore29 as menu
from functools import lru_cache
@lru_cache(1)
def allpred(path):
    with np.load(path/'habits/floor-dev.npz')as z:return {q:z[q]for q in z.files}
import numpy as np
def observed(folder,ix,style):
    z=allpred(folder)
    use=z['r']==ix
    g=z['g'][use];t=z['t'][use]
    a,h,u=z['p'][use].T
    r,b,l,bad,ll,strong,dry,still,moved,nc,jams,fed,sold,eligible=z['prior'][use].T
    yes=(eligible==1)&(strong==0)&(bad>=np.maximum(3,.105*t))
    if style<7:
        yes&=bad>=np.maximum(3,.116*t)
        if style==1:yes&=(t>=21)&(r<=.075)&(bad>=np.maximum(4,.158*t))&(l>.73)
        if style==5:yes&=(r<.1)&(l>np.where(t<21,.68,.56))&(t>=14)
        if style==6:yes&=(r<.08)&(l>np.where(t<29,.86,.77))&(t>=21)
    if style==7:yes&=(r<.18)&(a<.14)&(u>np.where(t<15,.88,.69))&(l>.35)
    if style==8:yes&=(r<.25)&(a<.12)&(u>np.where(t<15,.83,.68))
    if style==9:yes&=(r<.10)&(a<.09)&(l+u>np.where(t<21,1.65,1.34))
    if style==10:yes&=(t>=11)&(np.minimum(r,a)<.09)&(a<.32)&(u>.8)
    if style==11:yes&=(t>=11)&(a<.075)&(l+u>np.where(t<21,1.68,1.55))&(ll<-.43*t-2.)
    if style==12:yes&=(t>=11)&(a<.13)&(u>.85)&((l>.37)|(t>=29))
    if style==13:yes&=(t>=21)&(np.maximum(r,a)<.08)&(u+l>1.60)&(bad>=np.maximum(4,.139*t))
    if style==14:yes&=(t>=14)&(np.maximum(r,a)<.12)&(l+u>1.50)&(ll<-.50*t-1)
    if style==15:yes&=(l+u>np.where(t<15,1.56,1.35))&(np.maximum(a,r)<.12)&(ll<-.48*t-1.5)
    if style==16:yes&=(u>.80)&(l>.70)&(np.maximum(a,r)<.12)&(ll<-.47*t-2)
    if style==17:yes&=(u>.9)&(l>.82)&(np.maximum(a,r)<.08)&(ll<-.52*t-2)
    if style==18:yes&=(u>.935)&(l>.64)&(a<.06)&(r<.12)&(t>=11)
    if style==19:yes&=(a<.065)&(r<.105)&(l+u>np.where(t<=14,1.76,1.6))&(ll<-.58*t-1.5)
    if style==20:yes&=(u>.86)&(l>.6)&(np.maximum(a,r)<.09)&(ll<-.65*t-1)
    return g[::10],np.where(yes,t,400).reshape(-1,10).min(1)

def activation(r,k,style,names):
    labels,start=observed(BUILD,r,style)
    paths=sorted((WORK/'studies/dev/gale').glob(f'{r}-*.json'))
    lookup={f.stem.split('-',1)[1]:j for j,f in enumerate(paths)}
    n=len(start)//len(paths)
    scores=start.reshape(-1,n)[[lookup[name]for name in names]]
    if area(k)==2 and skew(k) and min(x[1]for x in costs(k)[3])<8 and style not in (3,4,8,9,11,12,14,15,16,17,18,19,20):
        scores[:]=400
    return scores.ravel()
def run(a):
    pool=W30/'studies'/'navgrid';pool.mkdir(exist_ok=True,parents=True)
    dlls={}
    jobs={}
    for item in a.nets:
        name,f,kind=item.split('_')
        if kind=='g':sim=geo
        elif kind=='j':sim=joint
        else:sim=menu
        if sim not in dlls:dlls[sim]=sim.library()if sim==menu else sim.simulator()
        if sim==menu:policy,head,sha0=sim.net(name)
        else:policy,sha0=sim.policy(name);head=None
        jobs[item]=sim,dlls[sim],policy,head,sha0,int(f),kind
    for r in (a.maps or list(range(40)))[a.offset::a.mod]:
        if [4,2,1,0,3][r%5]not in a.family:continue
        todo=[(item,style,pool/f'{r}-{item}-{style}.npz')for item in jobs for style in a.style if not (pool/f'{r}-{item}-{style}.npz').is_file() and not (WORK/'studies/fires'/f'{r}-{item}-{style}.npz').is_file()]
        if not todo:continue
        budget(a.guard);start=time.perf_counter()
        m,spec,k,partners,hz,ids,u=data('dev',r);n=len(hz)
        base=hz[:,:,10].sum(1);kit=config(spec,partners)
        names=['w-'+q.stem[3:]for q in partners]
        for dll in dlls.values():enable(dll,kit)
        op=(hz[:,:,18]==0).argmax(1)+1;op[hz[:,-1,18]==1]=400
        end=np.zeros((n,6),'i2')
        alts={style:activation(r,k,style,names)for style in a.style}
        gain=[];last=None
        for item,style,path in todo:
            sim,dll,policy,head,sha0,f,kind=jobs[item]
            if last!=item:
                form=tuple(np.ascontiguousarray(x,'i')for x in sim.frames(k,f))
                ptr=dll.forms29(len(form[0]),*(x.ctypes.data for x in (*form,policy)))
                last=item
            ids[:,2]=alts[style];assert np.all(ids[:,2]>=op)
            if head is not None:code=dll.sharedReplay(n,ids.ctypes.data,u.ctypes.data,hz.ctypes.data,head.ctypes.data,end.ctypes.data,None,*sim.MODE[int(kind)])
            else:code=dll.resumeRef29(n,ids.ctypes.data,u.ctypes.data,hz.ctypes.data,ptr,end.ctypes.data,None,1)
            assert 0<=code<max(9,n*.3),(r,code)
            np.savez_compressed(path,ref=sha0,base=base,res=end,delta=end[:,0]-base,at=ids[:,2],m=m,stamp=spec['map_hash'])
            gain.append((int((end[:,0]-base).sum()),item,style))
        print('gates',r,spec['family'],n,'best',max(gain),len(gain),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    ar=argparse.ArgumentParser()
    ar.add_argument('nets',nargs='+')
    ar.add_argument('--style',nargs='+',type=int,default=[6,11,13,16])
    ar.add_argument('--family',nargs='+',type=int,default=[0,1,2,4]);ar.add_argument('--maps',type=int,nargs='+')
    ar.add_argument('--offset',type=int,default=0);ar.add_argument('--mod',type=int,default=1)
    ar.add_argument('--guard',type=int,default=2400)
    a=ar.parse_args();run(a)

