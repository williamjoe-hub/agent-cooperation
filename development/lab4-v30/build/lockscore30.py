"""Re-simulate only episodes in which a corridor reservation can alter play."""
from vbench30 import *
from setup30 import *
def gather(a):
    budget(a.guard)
    agent,key,src=load_model(a.tag)
    from lockway30 import Reservation,protect
    from dynamics import step,encode,decode,initial
    from core import kitchen
    import submission
    orig=submission.Episode.act
    active=[-1]
    submission.Episode.act=lambda e,o:protect(e,o,orig(e,o),active[0])
    s.bench25.file=s.locator
    cases=collections.defaultdict(list)
    for group in a.pools:
        pool='dev' if group=='dev'else 'survey'
        for ix in range(40 if pool=='dev'else 48):
            if a.maps and ix not in a.maps:continue
            m,roster=s.getroster(pool,ix)
            spec=s.terrain(m)
            srcdir=HOME/'studies'/group/a.tag
            if not srcdir.exists():continue
            for path in sorted(srcdir.glob(f'{ix}-*.npz')):
                d=read(path.with_suffix('.json'))
                assert d['cfg']['agent']==key and spec['map_hash']==d['cfg']['map']
                name=d['name']
                with np.load(path)as f:batch=f['tr']
                k=kitchen(initial(spec,d['seeds'][0]))
                for i,rows in enumerate(batch):
                    for j,hz in enumerate(rows):
                        at=d['debug'][i*len(rows)+j]['aux'].get('start30',400)
                        if at>=363:continue
                        pos=hz[:,:2]//4
                        z0=tuple(hz[0,:2].tolist())
                        for mode in a.modes:
                            target=HOME/'studies/locks'/group/a.tag/(path.stem+f'_{i}_{j}_{mode}.json')
                            if target.exists():info=read(target);assert info['code']==sha(P/'lockway30.py')
                            else:
                                traffic=Reservation(k,mode)
                                begin=-1
                                if traffic.lanes:
                                    candidates=[t for t in range(at,363)if(pos[t,0],pos[t+1,0])in traffic.lanes]
                                    for t in candidates:
                                        q=hz[t];x=tuple(map(int,q[:4]))
                                        if i:x=x[1],x[0],x[3],x[2]
                                        z=x+(tuple(map(int,q[4:6])),())
                                        if traffic.choose(k,z,i,t,int(q[6]))!=q[6]:
                                            begin=t;break
                                before=d['orders'][i][j]
                                after=before
                                if begin>=0:
                                    seed=d['seeds'][j]
                                    o=initial(spec,seed)
                                    if j%2:o['players'].reverse()
                                    z=encode(k,o)
                                    agent.reset([seed+1+i],i)
                                    peer=(s.bob if name in s.BC else s.bench25.Local)(name,m,[seed+2-i],1-i)
                                    after=0;active[0]=mode
                                    changed=False
                                    for t in range(400):
                                        u=int(agent.act_batch([o])[0]);w=int(peer.act_batch([o])[0])
                                        if t<begin:assert u==hz[t,6] and w==hz[t,7],(ix,name,t,u,hz[t,6],w,hz[t,7])
                                        if t==begin:
                                            changed=u!=hz[t,6]
                                            assert changed,(ix,i,j,begin)
                                        z,order=step(k,z,*((w,u)if i else (u,w)));after+=order
                                        o=decode(k,z,t+1)
                                    print(group,ix,i,j,name,mode,begin,before,after,flush=True)
                                info=dict(code=sha(P/'lockway30.py'),start=begin,before=before,after=after,name=name,mode=mode,role=i,category=spec['family'],kind=d['group'])
                                save(target,info)
                            cases[(group,spec['family'],mode,d['group'])].append((info['before'],info['after'],info['start']))
            agent.sessions=[]
            s.retire(src)
    for key,summary in sorted(cases.items()):
        b,x,t=np.array(summary).T
        print(key,'activated',int((t>=0).sum()),'of',len(t),'gain',int((x-b).sum()),'zero',int((x==0).sum()-(b==0).sum()))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--pools',nargs='+',default=['dev','survey2'])
    ap.add_argument('--maps',nargs='+',type=int)
    ap.add_argument('--modes',nargs='+',type=int,default=[1])
    ap.add_argument('--guard',type=int,default=2270)
    gather(ap.parse_args())

