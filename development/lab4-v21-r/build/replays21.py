"""Export small, checked, self-contained local replay comparisons."""
from lab21 import *
from concurrent.futures import ProcessPoolExecutor
def select_cases():
    left,right=[read(D/'validation'/f'v{v}.json')['raw'] for v in (20,21)]
    result=[]
    for idx in (9,7,1,4,5):
        mats=[np.array([z['orders']for z in next(m for m in rows if m['idx']==idx)['rows']]) for rows in [left,right]]
        diff=mats[1]-mats[0]
        if not np.any(diff):continue
        for n in (diff.argmax(),diff.argmin(),np.argmin(np.abs(diff))):
            role,j=map(int,np.unravel_index(n,diff.shape))
            if (idx,role,j) not in result:result.append((idx,role,j))
    if not result:result.append((4,1,0))
    return result
cases=select_cases()
def extra():
    a,b=[read(R/'logs'/('hold-'+tag+'.json')) for tag in ('base','src')]
    assert a['archive']==freeze(R/'base') and b['archive']==freeze(R/'src')
    delta=np.array([x['counts'] for x in b['rows']])-np.array([x['counts'] for x in a['rows']])
    ans=[]
    # Choose distinct layouts when the transferred policies are identical.
    for n in ((delta.argmax(),delta.argmin())if np.ptp(delta) else [24,48]):
        m,i,j=map(int,np.unravel_index(n,delta.shape))
        ans.append((m,i,j))
    return ans

def targeted():
    rows=read(R/'shift/proof.json')['rows'][:12]
    a=np.array([v['rows']for v in rows])
    d=a[:,1]-a[:,0]
    return [(int(u//4),int(u%4//2),int(u%2))for u in (d.argmax(),d.argmin())]
solo_case,solo_slot=next((i,j) for i,x in enumerate(read(R/'team/audit-blind.json')) for j,(a,b)in enumerate(zip(x['v20'],x['v21'])) if b>a)
def run(ver):
    lib=R/('base' if ver==20 else 'src')
    sys.path[:0]=[str(lib),str(P12/'build/drift12')]
    from submission import Agent
    from dynamics import encode,initial,decode,step
    from core import kitchen
    import fixed
    fixed.D=D/'validation'
    assert Path(sys.modules['submission'].__file__).resolve().parent==lib
    log=read(D/'validation'/f'v{ver}.json')
    assert log['archive']==freeze(lib)
    samples=[]
    for idx,role,j in cases:
        spec=public()[idx]
        fixed.D=D/'validation'
        row=next(x for x in log['raw'] if x['idx']==idx)
        key=row['seed']+idx*100+j
        o=initial(spec,key)
        if j%2:o['players'].reverse()
        k=kitchen(o)
        z=encode(k,o)
        a=Agent(lib)
        a.reset([key+1+role],role)
        b=fixed.Fixed(row['peer'],idx,[key+2-role],1-role)
        frames=[]
        count=0
        def frame():
            return [*z[:4],list(z[4]),list(z[5]),count]
        for t in range(400):
            x,y=a.act_batch([o])[0],b.act_batch([o])[0]
            if role:x,y=y,x
            frames.append(frame()+[int(x),int(y)])
            z,r=step(k,z,x,y)
            o=decode(k,z,t+1)
            count+=r
        assert count==row['rows'][role]['orders'][j],(ver,idx,role,j,count)
        frames.append(frame()+[-1,-1])
        label={9:'多房间',7:'瓶颈',1:'短环',3:'隔间双锅',4:'长环',6:'环形',5:'开放'}[idx]
        samples.append(dict(board=spec['grid'],pots=list(k.pots),frames=frames,peer='PG',name=label))
    transfer=read(R/'logs'/('hold-'+lib.name+'.json'))
    names={'open':'开放','ring':'环形','bottleneck':'瓶颈','multiroom':'多房间','handoff':'分区'}
    for idx,role,j in extra()+targeted():
        if len(samples)<len(cases)+len(extra()):
            spec=transfer['maps'][idx]
            row=transfer['rows'][idx]
            seeds=[row['seed']+u*1921 for u in range(6)]
        else:
            c=read(R/'shift/proof.json')['rows'][idx]
            spec=generate(c['f'],c['seed'])
            row={'peer':c['who'],'counts':np.array(c['rows'][ver-20]).reshape(2,2)}
            seeds=[c['seed']+81334+c['q']*319+u for u in range(2)]
        a=Agent(lib)
        a.reset([s+role+1 for s in seeds],role)
        b=peer(row['peer'])
        b.reset([s+2-role for s in seeds],1-role)
        obs=[initial(spec,s) for s in seeds]
        for o in obs[1::2]:o['players'].reverse()
        k=kitchen(obs[0])
        world=[encode(k,o)for o in obs]
        frames=[];count=0
        for t in range(400):
            x,y=a.act_batch(obs),b.act_batch(obs)
            if role:x,y=y,x
            z=world[j]
            frames.append(frame()+[int(x[j]),int(y[j])])
            for u,state in enumerate(world):
                world[u],reward=step(k,state,x[u],y[u])
                obs[u]=decode(k,world[u],t+1)
                if u==j:count+=reward
        z=world[j]
        frames.append(frame()+[-1,-1])
        assert count==row['counts'][role][j]
        samples.append(dict(board=spec['grid'],pots=list(k.pots),frames=frames,peer=row['peer'],name='新图 · '+names[spec['family']]))
    case=read(R/'team/audit-blind.json')[solo_case]
    spec=generate(case['family'],case['seed'])
    key=case['origin']+solo_slot
    o=initial(spec,key)
    if solo_slot%2:o['players'].reverse()
    k=kitchen(o);z=encode(k,o)
    a,b=Agent(lib),Agent(lib)
    a.reset([key],0);b.reset([key],1)
    frames=[];count=0
    for t in range(400):
        x,y=a.act_batch([o])[0],b.act_batch([o])[0]
        frames.append(frame()+[int(x),int(y)])
        z,inc=step(k,z,x,y);count+=inc
        o=decode(k,z,t+1)
    frames.append(frame()+[-1,-1])
    assert count==case[f'v{ver}'][solo_slot]
    samples.append(dict(board=spec['grid'],pots=list(k.pots),frames=frames,peer='同版本',name='分区新图 · 自协作'))
    return samples
if __name__=='__main__':
    with ProcessPoolExecutor(2,max_tasks_per_child=1) as pool:
        old,new=list(pool.map(run,(20,21)))
    data=[]
    for (idx,role,episode),a,b in zip(cases+extra()+targeted()+[(solo_case,0,solo_slot)],old,new,strict=True):
        assert a['board']==b['board'] and a['pots']==b['pots']
        assert a['frames'][0][:7]==b['frames'][0][:7]
        split=next((t for t,(x,y)in enumerate(zip(a['frames'],b['frames']))if x[7+role]!=y[7+role]),None)
        change=b['frames'][-1][6]-a['frames'][-1][6]
        a['name']+=' · '+('进步' if change>0 else '退步' if change<0 else '持平')
        data.append(dict(board=a['board'],pots=a['pots'],peer=a.get('peer','PG'),name=a.get('name'),role=role,episode=episode+1,split=split,streams=[a['frames'],b['frames']]))
        print(idx,split,a['frames'][-1][6],b['frames'][-1][6])
    js='const REPLAYS = '+json.dumps(data,separators=(',',':'),default=int)+';\n'
    (R/'data.js').write_bytes(js.encode())
    page=(R/'index.html').read_text(encoding='utf8').replace('<script src="data.js"></script>', '<script>'+js+'</script>')
    page=page.replace('<script src="viewer.js"></script>', '<script>'+(R/'viewer.js').read_text(encoding='utf8')+'</script>')
    (R/'replay.html').write_bytes(page.encode())


