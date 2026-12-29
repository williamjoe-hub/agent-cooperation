"""Export small, checked, self-contained local replay comparisons."""
from lab15 import *
from concurrent.futures import ProcessPoolExecutor
cases=[(7,0,5),(9,0,8),(6,0,10),(1,1,0),(4,0,8),(1,0,19)]
def run(ver):
    lib=R/('base' if ver==14 else 'src')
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
        samples.append(dict(board=spec['grid'],pots=list(k.pots),frames=frames))
    return samples
if __name__=='__main__':
    with ProcessPoolExecutor(2,max_tasks_per_child=1) as pool:
        old,new=list(pool.map(run,(14,15)))
    data=[]
    for (idx,role,episode),a,b in zip(cases,old,new,strict=True):
        assert a['board']==b['board'] and a['pots']==b['pots']
        assert a['frames'][0][:7]==b['frames'][0][:7]
        split=next((t for t,(x,y)in enumerate(zip(a['frames'],b['frames']))if x[7+role]!=y[7+role]),None)
        data.append(dict(board=a['board'],pots=a['pots'],peer='PG',role=role,episode=episode+1,split=split,streams=[a['frames'],b['frames']]))
        print(idx,split,a['frames'][-1][6],b['frames'][-1][6])
    js='const REPLAYS = '+json.dumps(data,separators=(',',':'),default=int)+';\n'
    (R/'data.js').write_bytes(js.encode())
    page=(R/'index.html').read_text(encoding='utf8').replace('<script src="data.js"></script>', '<script>'+js+'</script>')
    page=page.replace('<script src="viewer.js"></script>', '<script>'+(R/'viewer.js').read_text(encoding='utf8')+'</script>')
    (R/'replay.html').write_bytes(page.encode())

