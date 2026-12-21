"""Isolated one-core retest of verification cases with high concurrent timings."""
from runtime7 import *
def main():
    rec=json.loads((LOG/'verify.json').read_bytes())
    mod=load_harness()
    j=mod
    assert rec['archive_sha256']==file_hash(ZIP)
    vals=rec['source']['conditions']+rec['archive']['conditions']
    cases={(row['map'],row['role']) for row in vals if row['act_total_s']>90 or row['batch_max_ms']>4000}
    cases.add(('cramped_room',1))
    data=dict(archive_sha256=rec['archive_sha256'],sources={'verify.json':file_hash(LOG/'verify.json')},rows=[])
    layouts={m["id"]:m for m in evaluator.ev.maps_for("quick")}
    with TemporaryDirectory(prefix='lab4verifycpu-') as t:
        folder=Path(t).resolve()
        with ZipFile(ZIP) as f:f.extractall(folder)
        for m,role in sorted(cases):
            spec=layouts[m]
            old=[r for r in vals if (r['map'],r['role'])==(m,role)]
            assert len(old)==2 and old[0]['orders']==old[1]['orders']
            row=dict(map=m,partner=rec['partner'],role=role,env_seeds=rec['env_seeds'],random_spawn=spec['source']=='generated',swap_starts=True,orders=old[0]['orders'],
                act_seconds=max(o['act_total_s'] for o in old),max_batch_seconds=max(o['batch_max_ms'] for o in old)/1000)
            row['seeds'+str(role)]=rec['agent_seeds']
            row['seeds'+str(1-role)]=rec['partner_seeds']
            job=('verify',data['sources']['verify.json'],spec,row,['act_seconds','max_batch_seconds'])
            res=j.replay(folder,job,400,os.environ.copy())
            assert res['orders_verified']
            data['rows'].append(res)
    write_json(LOG/'verify-latency7.json',data)
if __name__=='__main__':main()

