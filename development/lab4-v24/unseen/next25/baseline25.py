"""Fresh differential check of the accelerated evaluation against the unmodified V22-S Zip."""
if __name__=='__main__':
    import resource25
    resource25.wait()
from paired25 import *
import audit25

def main():
    root=D/'review25'
    records=root/'samples'
    prior=root/'unmodified'
    prior.mkdir(exist_ok=True)
    bench.trial=lambda j,n,k,v:prior/f'{j}-{n}-{k}-{v}.dat'
    os.environ['FULL']='1'
    os.environ.pop('FAST',None)
    os.environ.pop('REFERENCE',None)
    os.environ.pop('SCREEN',None)
    meta=audit25.package()
    agent=bench.agent()
    rows=[]
    for j in (0,7,11,13):
        if free_virtual()<2048:
            purge();resource25.wait()
        name=name_for(j,'bc')
        fresh=bench.run(agent,j,name,2,'v22')
        assert bench.Episode.act is bench.ORIG
        packed=read(records/f'{j}-{name}-2-v22.dat')
        assert fresh['scores']==packed['scores']
        for v,(a,b)in enumerate(zip(fresh['traces'],packed['traces'])):
            for t,(x,y)in enumerate(zip(a,b)):
                assert x==y,(j,name,v,t,x,y)
        dig=hashlib.sha256(bytes(z[6]for tr in fresh['traces']for z in tr)).hexdigest()
        row=dict(j=j,name=name,scores=fresh['scores'],frames=1600,sha256=dig,elapsed=fresh['cost'])
        print(row,flush=True)
        rows.append(row)
        purge()
    (root/'verified-v22.json').write_text(json.dumps(dict(baseline=meta,rows=rows),indent=1),encoding='utf8')
if __name__=='__main__':main()
