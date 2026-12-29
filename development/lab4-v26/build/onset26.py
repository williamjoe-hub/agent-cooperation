"""Quick paired screen of switching times. Always run accepted combinations through full episodes afterwards."""
from family26 import *
def pulse(m):
    if m in (2,8):return dict(bc=deck('novice',m)[:3]+deck('crew',m)[4:],unseen=deck('crew',m)[:4]+deck('past',m)+deck('long',m)[:4],long=deck('long',m)[4:],bad=deck('evolve',m)[:-1]+deck('novice',m)[3:])
    if m==3:return dict(grid=deck('evolve',m),imit=deck('crew',m)[4:]+deck('novice',m)[:3],extra=deck('crew',m)[:4],raw=deck('cold',m),corner=[f'pg24_{j}'for j in range(1,5)])
    return school(m)
def sims26(m,kind,groups=None):
    fork25.getfamilies=pulse
    return Roller(m,kind,groups)
def collect26(m):
    p=bank(B/'fit25_arrival10.npz')
    k=kitchen(initial(public()[m],16))
    for names in pulse(m).values():
        for name in names:
            if not path('base',m,name).exists():continue
            profile(m,name,k,p)
def when(a,mode):
    if mode<12:return timing(a,mode)
    rule,bc,warm,pg,cold,t,bad,strong,dry,pause,still,hold,jams,served,fed,plated=(a[:,:,j]for j in range(a.shape[2]))
    mean=pg.cumsum(1)/(1+np.arange(pg.shape[1]))
    last=np.c_[np.zeros(len(pg)),pg[:,:-1]]
    ok=(bad>=np.maximum(3,.15*t))&(strong<.5)
    stall=(dry>=24)|(pause>=8)|(hold>=22)|(still>=12)
    if mode==12:g=(pg>.88)&(mean>.60)&(t>=21)
    if mode==13:g=(pg>.81)&(last>.68)&(t>=21)
    if mode==14:g=(pg>.91)&(mean>.77)&(t>=21)
    if mode==15:g=(pg>.90)&(mean>.58)&(t>=21)|(stall&(pg>.62)&(mean>.31))
    if mode==16:g=(pg>.86)&(mean>.64)&(t>=15)|(stall&(pg>.75))
    if mode==17:g=(pg>.72)&(mean>.5)&(t>=15)&(pg>last*.4)
    if mode==18:g=(warm>.81)&(t>=15)&(bad>=np.maximum(3,.19*t))
    if mode==19:g=(warm>.65)&(t>=11)
    if mode==20:g=((warm>.92)&(t>=21)&(bad>=np.maximum(4,.19*t)))|(stall&(warm>.58))
    if mode==21:g=(t>=15)&(bad>=np.maximum(3,.18*t))
    if mode==22:g=(t>=11)
    if mode==23:g=stall&(warm>.4)
    if mode==24:g=(pg<.21)&(t>=15)
    if mode==25:g=(warm>.70)&(pg<.16)&(t>=21)
    if mode==26:g=(cold>.62)&(pg<.18)&(t>=15)
    if mode==27:g=(warm+bc>.73)&(t>=15)
    return np.where(g&ok,t,400).min(1)
def run(a):
    m=a.m;guard(a.guard)
    collect26(m)
    obj=sims26(m,a.kind,a.groups)
    arr=trace_t(m,obj.names)
    output=D/'forks'/f'onset_{a.label}_{a.tag}.json'
    rows=[]
    if output.exists():rows=read(output)['rows']
    tests={key:when(arr,key)for key in a.modes}
    data=dict(m=m,tag=a.tag,peers=obj.names,ids=obj.ids[:,1].tolist(),family=obj.group.tolist(),base=obj.base.tolist(),side=obj.side.tolist(),source=sha(__file__),rows=rows)
    done={(r['at'],r['flag'],r['mode']) for r in rows}
    for epoch in a.epochs:
        f=ACT/a.tag/f'net{epoch}.npz'
        if not f.exists():continue
        for mode,t in tests.items():
            for flag in a.flags:
                if (epoch,flag,mode) in done:continue
                if available()<3550:guard(4800)
                st=obj.test(a.tag,epoch,t,flag)
                assert (st[t>=400,0]==obj.base[t>=400]).all()
                rows.append(dict(at=epoch,mode=mode,flag=flag,score=st[:,0].tolist(),time=t.tolist()))
                obj.show(st,(a.tag,epoch,mode,flag))
                save(output,data)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind');p.add_argument('m',type=int);p.add_argument('tag')
    p.add_argument('--epochs',nargs='+',type=int,required=True);p.add_argument('--modes',nargs='+',type=int,required=True)
    p.add_argument('--flags',nargs='+',type=int,default=[0]);p.add_argument('--guard',type=int,default=4750)
    p.add_argument('--groups');p.add_argument('--label',default='a')
    run(p.parse_args())
