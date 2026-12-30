"""Compare trained heads on identical, actually observed rollout prefixes. Screening only."""
from setup30 import *
import spot29 as dev,straitscore30 as flow,junctionscore30 as port,helmscore30 as pier
from pair30 import sources
from pierboard30 import tr,layout
import odysseyscore30 as odyssey
import transitscore30 as transit
import argparse,wakescore30 as wake,collections,galleyscore30 as galley
def prefix(d,pool,tag,r,turn):
    folder=HOME/'studies'/pool/tag
    m,table=dev.getroster('dev'if pool=='dev'else 'survey',r)
    spec=dev.terrain(m)
    paths=[folder/f'{r}-{key}.json'for key in table['ppo']]
    files=[dev.locator(m,key)for key in table['ppo']]
    if not all(path.is_file() for path in paths):return
    k,board,g=layout(spec)
    g=transit.road.encode(k,transit.mix.local(k,g))
    binder=d.prepare24(1,k.w,len(board),board.ctypes.data,None,0)
    assert binder==2
    d.setup25()
    w=tr.joined(tr.pad(f,len(board))for f in files);d.bank24(len(files),w.ctypes.data)
    base=sources(pool,'dory',r)
    assert base
    actions=[];record=[];random=[];scores=[];real=[]
    for j,(f,path)in enumerate(zip(files,paths)):
        desc=read(path)
        compare=read(base/path.name)
        assert sha(f)==desc['cfg']['peer']==compare['cfg']['peer']and desc['seeds']==compare['seeds']
        assert desc['cfg']['map']==spec['map_hash']
        with np.load(path.with_suffix('.npz'))as z:batch=z['tr']
        for i in (0,1):
            for n,z in enumerate(batch[i]):
                index=i*len(batch[0])+n
                t=desc['debug'][index]['aux'].get('start30',400)
                if turn and t<400:t=max(t,turn)
                actions.append([i,j,t])
                record.append(z)
                random.append(np.random.default_rng(desc['seeds'][n]+2-i).random(400))
                scores.append(compare['orders'][i][n])
                real.append(desc['orders'][i][n])
                assert z[:,10].sum()==real[-1]
    return g,np.array(actions,'i2'),np.array(random,'f'),np.array(record,'i2'),np.array(scores,'i'),np.array(real,'i')
def run(cfg):
    budget(cfg.guard)
    models={};apis={}
    for name in cfg.name:
        root=HOME/'nets'/name;items=read(root/'current.json')['checkpoints']
        for tick,stamp in items.items():
            if cfg.ticks and int(tick)not in cfg.ticks:continue
            file=root/f'net{tick}.npz'
            assert sha(file)==stamp
            with np.load(file)as f:w=14081 if len(f['A'])==1408 and len(f['c'])==256 else len(f['A'])
            api={640:pier,896:port,1088:flow,1408:wake,14081:odyssey,1792:transit,1920:galley}[w]
            models[name+tick]=(w,api.model_read(file),stamp);apis[w]=api.host()
    assert models
    rows=collections.defaultdict(list)
    for pool in cfg.pools:
        count=40 if pool=='dev'else 48
        for r in range(count):
            family=[4,2,1,0,3][r%5]if pool=='dev'else[1,2,4,0][r%4]
            if family not in cfg.families:continue
            if cfg.maps is not None and r not in cfg.maps:continue
            box=HOME/'studies'/'rafts'/pool/cfg.source
            box.mkdir(parents=True,exist_ok=True)
            for width,d in apis.items():
                dataset=None
                for label,(w,net,checksum)in models.items():
                    if w!=width:continue
                    for mix in cfg.mix:
                        f=box/f'{r}_{label}_{mix}_{cfg.after}.npz'
                        if not f.exists():
                            if dataset is None:dataset=prefix(d,pool,cfg.source,r,cfg.after)
                            if dataset is None:break
                            g,ids,u,hz,b,y=dataset
                            out=np.zeros((len(b),6),'i2')
                            v=d.replay30(g.ctypes.data,len(b),ids.ctypes.data,u.ctypes.data,hz.ctypes.data,net.ctypes.data,out.ctypes.data,-1,mix,None)
                            assert 0<=v<max(7,len(b)//4),(pool,r,v)
                            np.savez_compressed(f,sha=checksum,real=y,base=b,ids=ids,result=out)
                        else:
                            with np.load(f)as data:
                                assert data['sha']==checksum
                                y,b,ids,out=(data[z] for z in ('real','base','ids','result'))
                        a=out[:,0]
                        rows[family,label,mix,pool].append([len(a),int((a-b).sum()),int((a==0).sum()-(b==0).sum()),
                            int((ids[:,2]<400).sum()),int((a-y).sum()),int((a!=y).sum()),int(out[:,1].sum()),
                            int((a-b)[ids[:,0]==0].sum()),int((a-b)[ids[:,0]==1].sum())])
    for key,data in sorted(rows.items()):
        n,gain,zeros,trig,diff,changed,hit,left,right=np.sum(data,axis=0)
        print(*key,'n',n,'gain %+d'%gain,'zeros %+d'%zeros,'active',trig,'vsref %+d (%d)'%(diff,changed),'jam %.1f'%(hit/n),'roles',left,right,'map',[x[1] for x in data],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source');p.add_argument('name',nargs='+')
    for text,default in [('mix',[1]),('ticks',None),('maps',None),('families',[4,2])]:p.add_argument('--'+text,type=int,nargs='+',default=default)
    p.add_argument('--pools',nargs='+',default=['dev','survey2'])
    p.add_argument('--guard',type=int,default=2140);p.add_argument('--after',type=int,default=0)
    run(p.parse_args())

