"""Make the short opening variant with identical PPO clipping and optimizer code."""
from pathlib import Path
b=Path(__file__).resolve().parent
s=(b/'scheduletrain29.py').read_text('utf8')
def swap(a,v):
    global s
    assert a in s,a[:90]
    s=s.replace(a,v)
def span(a,v,t):
    global s
    x=s.index(a);y=s.index(v,x+len(a));s=s[:x]+t+s[y:]
swap('scheduler29.dll','dawnroom29.dll')
swap('schedulerhall29.dll','dawnhall29.dll')
swap("('train29',[I,I,I]+[U]*9+[I],I)","('tutorial29',[I]*4+[U]*10+[I],I)")
swap("budget(3300)","budget(cfg.guard)")
swap("BUILD/'schedule29.hpp'","BUILD/'schedule29.hpp',BUILD/'dawn29.hpp',BUILD/'dawnbuild29.py',BUILD/'schoolstarts'/f'm{m}.json'")
swap("dll,starts=load(m,names)",r"""dll,starts=load(m,names)
    warm=BUILD/'schoolstarts';sources=read(warm/f'm{m}.json')
    snapshots=[]
    for who in names:
        path=warm/f'{m}-{who}.npz'
        assert sha(path)==sources['hashes'][who] and sources['config']['peers'][who]==sha(locate(m,who))
        snapshots.append(np.load(path)['tr'])
    library=np.stack(snapshots)
    prefix=library.shape[3]
    assert library.shape[1]==2 and prefix==18
    assert cfg.limit<=350 and cfg.minend>prefix+8 and cfg.limit>=cfg.end
    roll=0
""")
span('        pairs=starts[g.integers(len(starts),size=n)]','        assert 0<size<=400*n',r'''        peer=probs[g.integers(len(probs),size=n)]
        temp=g.uniform(cfg.low,cfg.high,size=n).astype('f')
        sel=g.integers(library.shape[2],size=n)
        side=np.arange(n)%2
        fixed=int(not validate)
        when=np.empty((n,3),'i')
        when[:,0]=g.choice([4,6,8,9,11,12,14,15,17],size=n)
        when[:,1]=g.integers(cfg.minend,cfg.end+1,size=n)
        when[:,2]=g.integers(cfg.limit,cfg.limit+42,size=n)
        if validate:
            peer=np.array(np.linspace(0,count-1,n),'i');temp[:]=1.;when[:]=[9,(cfg.minend+cfg.end)//2,142]
        else:
            for v in [peer,temp,sel,when]:
                v[2::4]=v[::4];v[3::4]=v[1::4]
        traces=library[peer,side,sel].copy()
        # Wait for visible behavioral deviations from a normal scripted trajectory.
        ok=(traces[:,:,4]==0)&(traces[:,:,5]>=2)
        shifted=np.where(ok.any(1),ok.argmax(1),prefix)
        when[:,0]=np.maximum(when[:,0],shifted)
        raw=tr.joined(slow if validate else p)
        size=dll.tutorial29(int(g.integers(1,1<<30)),n,int(validate),prefix,
                  *(a.ctypes.data for a in (traces,peer,temp,when,raw,frozen,xbuf,hbuf,rbuf,lens)),int(m!=7 and m!=1))
''')
swap('np.add.reduceat(z[:,4],first)==400','np.add.reduceat(z[:,4],first)==when[:,2]-when[:,0]')
swap('fixed=fixed,steps=400*n','fixed=fixed,steps=int(z[:,4].sum()),windows=when.tolist()')
swap('        history.append(row)','        nonlocal roll\n        history.append(row);roll+=row["steps"]')
swap('        reward-=cfg.cost*timecost',r'''        due=startstep+timecost
        bonus=1.+cfg.bonus*np.maximum(0.,1.-due/float(cfg.limit))
        reward*=bonus
        reward-=cfg.cost*timecost''')
swap("assert before.min()>0","assert before[active>0].min()>0")
swap('np.clip(.65*paired(400)+.23*paired(151)+.12*paired(91)-.45*paired(0),-2.25,2.25)','np.clip(.66*paired(400)+.23*paired(82)+.11*paired(43),-2.5,2.5)')
swap('if j==0:adjust[:-256]*=cfg.adapt','if j==0:adjust[:-480]*=cfg.adapt')
swap("env_steps=step*400*n","env_steps=roll")
swap("pair=3).items()", "pair=3,guard=2820,minend=36,end=72,limit=117,bonus=1.4).items()")
swap("if step%20==0:budget()", "if step%20==0:budget(2450)")
(b/'dawntrain29.py').write_text(s,encoding='utf8',newline='\n')

