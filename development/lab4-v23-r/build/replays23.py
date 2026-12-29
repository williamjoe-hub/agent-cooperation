"""Export selected paired episodes, checking each score against its archived result."""
from lab23 import *
import subprocess
names={'open':'开放','ring':'环形','bottleneck':'瓶颈','multiroom':'多房间','handoff':'分区'}
def cases():
    pages=[read(R/'logs'/(('revised' if ver=='src' else 'base')+'-fresh.json')) for ver in ['base','src']]
    assert all(p['archive']==freeze(R/('revised/src' if ver=='src' else 'base'))for p,ver in zip(pages,['base','src']))
    out=[]
    for idx in (0,1,4,6,9):
        mats=[np.array([r['orders'] for r in p['rows'][7*idx+1:7*idx+7]]) for p in pages]
        d=mats[1]-mats[0]
        if np.ptp(d)==0:continue
        for j in [np.argmax(d),np.argmin(d)]:
            u,v=map(int,np.unravel_index(j,d.shape))
            row=pages[0]['rows'][7*idx+1+u]
            out.append(dict(typ="bc",idx=idx,name={0:'单锅',1:'短环',2:'短传',4:'长环',6:'大环',7:'瓶颈',9:'多房间'}[idx],
                       i=row['role'],j=v,peer=row['partner'],row=row,counts=[int(x[u,v])for x in mats]))
    val=[read(D/'validation/v22.json'),read(R/'revised/logs/pg.json')]
    val[1]['raw']=val[1]['rows'][:7]
    assert all(x['archive']==freeze(R/('revised/src' if ver=='src' else 'base'))for x,ver in zip(val,['base','src']))
    for idx in (9,1,4):
        rows=[next(r for r in p['raw'] if r['idx']==idx)for p in val]
        mats=[np.array([r['orders']for r in x['rows']])for x in rows]
        d=mats[1]-mats[0]
        if np.ptp(d)==0:continue
        for j in [np.argmax(d),np.argmin(d)]:
            u,v=map(int,np.unravel_index(j,d.shape))
            row=rows[0]
            out.append(dict(typ="pg",idx=idx,name={0:'单锅',1:'短环',4:'长环',9:'多房间'}[idx],i=u,j=v,peer='PG',row=row,counts=[int(x[u,v])for x in mats]))
        break
    for suite,idx in [('mix',19),('fresh',17),('fresh',18)]:
        source=[read(R/'logs'/(ver+'-'+suite+'.json')) for ver in ('base','revised')]
        assert [a['archive'] for a in source]==[a['archive']for a in pages]
        offset=70+(idx-10)*5
        mats=[np.array([r['orders']for r in p['rows'][offset+1:offset+5]]) for p in source]
        d=mats[1]-mats[0]
        for j in (np.argmax(d),np.argmin(d)):
            u,v=map(int,np.unravel_index(j,d.shape))
            if d[u,v]==0:continue
            row=source[0]['rows'][offset+1+u]
            out.append(dict(typ='new',idx=idx,name="新图 · "+names[row['family']],i=row['role'],j=v,peer=row['partner'],row=row,spec=source[0]['maps'][idx],counts=[int(a[u,v])for a in mats]))
    return out
def run(ver):
    lib=R/("revised/src" if ver=="src" else "base")
    sys.path[:0]=[str(lib),str(P12/'build/drift12')]
    from submission import Agent
    from dynamics import encode,initial,decode,step
    from core import kitchen
    import fixed
    fixed.D=D/'validation'
    assert Path(sys.modules['submission'].__file__).resolve().parent==lib
    batch=cases()
    samples=[]
    for case in batch:
        i=case['i'];j=case['j'];idx=case['idx'];row=case['row']
        if case['typ'] in ('new','bc'):
            spec=case['spec'] if case['typ']=='new' else public()[idx]
            key=row[f'seeds{i}'][j]
            obs=read(D/'starts23.json')[str(idx)][j]
            b=peer(case['peer']);b.reset([row[f'seeds{1-i}'][j]],1-i)
        else:
            spec=public()[idx]
            env=row['seed']+idx*100+j
            obs=initial(spec,env)
            if j%2:obs['players'].reverse()
            key=env+1+i
            b=fixed.Fixed(row['peer'],idx,[env+2-i],1-i)
        a=Agent(lib);a.reset([key],i)
        k=kitchen(obs);z=encode(k,obs)
        frames=[];count=0
        def frame(x,y):return [*z[:4],list(z[4]),list(z[5]),count,int(x),int(y)]
        for t in range(400):
            x,y=a.act_batch([obs])[0],b.act_batch([obs])[0]
            if i:x,y=y,x
            frames.append(frame(x,y))
            z,n=step(k,z,x,y);count+=n
            obs=decode(k,z,t+1)
        frames.append(frame(-1,-1))
        assert count==case['counts'][int(ver=='src')],(case['typ'],ver,idx,i,j,case['counts'],count)
        samples.append(dict(board=spec['grid'],pots=list(k.pots),frames=frames,peer=case['peer'],name=case['name']))
    save(D/f'frames-{ver}.json',samples)
def combine():
    old,new=[read(D/f'frames-{v}.json')for v in ('base','src')]
    data=[]
    for c,a,b in zip(cases(),old,new,strict=True):
        assert a['board']==b['board'] and a['pots']==b['pots'] and a['frames'][0][:7]==b['frames'][0][:7]
        role=c['i']
        split=next((t for t,(x,y) in enumerate(zip(a['frames'],b['frames']))if x[7+role]!=y[7+role]),None)
        change=b['frames'][-1][6]-a['frames'][-1][6]
        a['name']+=' · '+('进步' if change>0 else '退步' if change<0 else '持平')
        data.append(dict(board=a['board'],pots=a['pots'],peer=a['peer'],name=a['name'],role=role,episode=c['j']+1,split=split,streams=[a['frames'],b['frames']]))
        print(a['name'],c['counts'],flush=True)
    js='const REPLAYS = '+json.dumps(data,separators=(',',':'),default=int)+';\n'
    (R/'data.js').write_bytes(js.encode())
    page=(R/'index.html').read_text(encoding='utf8').replace('<script src="data.js"></script>', '<script>'+js+'</script>')
    page=page.replace('<script src="viewer.js"></script>', '<script>'+(R/'viewer.js').read_text(encoding='utf8')+'</script>')
    (R/'replay.html').write_bytes(page.encode())
    save(R/'logs/replay.json',dict(archive=freeze(R/'revised/src'),digest=sha(R/'replay.html'),cases=[{k:v for k,v in c.items()if k!='row'}for c in cases()]))
if __name__=='__main__':
    if len(sys.argv)==1:
        for mode in ('starts','base','src'):
            subprocess.run([sys.executable,'-E','-B',str(Path(__file__)),mode],check=True)
        combine()
    elif sys.argv[1]=='starts':
        from arena.engine import Engine
        rows=read(R/'logs/base-fresh.json')['rows']
        starts={}
        for case in cases():
            if case['typ']=='pg':continue
            idx=case['idx']
            spec=case['spec'] if case['typ']=='new' else public()[idx]
            if str(idx)not in starts:starts[str(idx)]=Engine(spec).reset(case['row'])
        save(D/'starts23.json',starts)
    elif sys.argv[1]=='combine':combine()
    else:run(sys.argv[1])

