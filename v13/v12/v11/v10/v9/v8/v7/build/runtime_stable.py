"""Isolate the maximum-duration V7-S conditions and the old latency outliers."""
from runtime7 import *
D=ROOT/'stable'
def get(p):return json.loads(p.read_bytes())
def main():
    check=evaluator.check()
    sig=file_hash(D/'oj.zip')
    assert sig==get(D/'selection.json')['archive']==get(D/'tests.json')['archive']
    sources,base=candidates(file_hash(ZIP),check)
    sources['tests.json']=file_hash(D/'tests.json')
    specs=evaluator.ev.maps_for("quick")
    rows=[(v['suite'],sources['tests.json'],specs[v['index']],r) for v in get(D/'tests.json')['trials'] if v['candidate']=='stable' for r in v['rows']]
    extra={}
    for m in ('max_batch_seconds','act_seconds'):
        i=max(range(len(rows)),key=lambda k:rows[k][3][m])
        extra.setdefault(i,[]).append(m)
    jobs=[(*rows[i],metrics) for i,metrics in extra.items()]
    for j in base:
        if j[2]['id'] not in ('forced_coord','known-multiroom'):jobs.append(j)
    v=get(LOG/'verify.json')
    l=[row for row in v['archive']['conditions'] if row['map']=='cramped_room' and row['role']==1][0]
    spec=specs[0]
    assert l['map']==spec['id']
    row=dict(map=l['map'],partner=v['partner'],role=1,env_seeds=v['env_seeds'],random_spawn=spec['source']=='generated',swap_starts=True,orders=l['orders'],act_seconds=l['act_total_s'],max_batch_seconds=l['batch_max_ms']/1000,seeds0=v['partner_seeds'],seeds1=v['agent_seeds'])
    sources['verify.json']=file_hash(LOG/'verify.json')
    jobs.append(('verify',sources['verify.json'],spec,row,['act_seconds','max_batch_seconds']))
    mod=load_harness()
    data=dict(archive_sha256=sig,sources=sources,limits=LIMITS,rows=[])
    with TemporaryDirectory() as t:
        folder=Path(t).resolve()
        with ZipFile(D/'oj.zip') as z:z.extractall(folder)
        for job in jobs:
            r=mod.replay(folder,job,400,os.environ.copy())
            assert r['orders_verified']
            data['rows'].append(r)
    assert file_hash(D/'oj.zip')==sig
    write_json(D/'runtime.json',data)
if __name__=='__main__':main()
