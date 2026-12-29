"""Rerun only the kitchens whose policies can change between V8 and the refinement."""
from lab8 import *
from run8 import one, mp, TemporaryDirectory
def changes(version):
    with zipfile.ZipFile(R/'oj.zip') as a,zipfile.ZipFile(version/'oj.zip') as b:
        assert sorted(a.namelist())==sorted(b.namelist())
        changed=[p for p in a.namelist() if a.read(p)!=b.read(p)]
        assert set(changed)<=set(['passage8.py','corridor.py','relay_handoff.py'])
        assert all(b.read(n)==(version/'src'/n).read_bytes() for n in b.namelist())
        return changed
def relevant(spec,diff):
    from coord import load_library
    from core import kitchen
    from dynamics import initial
    from passage8 import difficult
    from relay_handoff import layout
    o=initial(spec,0);k=kitchen(o)
    known=load_library(R/'src/skills.npz').get(tuple(map(tuple,o['objects'])))
    if 'relay_handoff.py' in diff and layout(k) is not None:return True
    return bool(set(diff).intersection({'corridor.py','passage8.py'}) and not known and difficult(k))
def main():
    ver=R/'refined'
    modified=changes(ver)
    sig=sha(ver/'oj.zip')
    data={suite:read(R/'logs'/f'src-{suite}.json') for suite in ('prior','blind')}
    jobs=[]
    rerun={s:[] for s in data}
    with TemporaryDirectory() as tmp:
        src=Path(tmp).resolve()
        with zipfile.ZipFile(ver/'oj.zip') as z:z.extractall(src)
        for suite,row in data.items():
            assert row['archive']==freeze(R/'src')
            assert row['script']==sha(D/'run8.py') and row['design']==sha(D/'design.json')
            for i,spec in enumerate(row['maps']):
                if relevant(spec,modified):
                    jobs.append((src,suite,i,spec,sig))
                    rerun[suite].append(i)
        with mp.get_context('spawn').Pool(4,maxtasksperchild=1) as pool:
            for job,run in zip(jobs,pool.imap(one,jobs,chunksize=1),strict=True):
                _,suite,i,spec,_=job
                assert run['sig']==sig
                d=data[suite]
                ids=[j for j,r in enumerate(d['rows']) if r['map']==spec['id']]
                for j,res in zip(ids,run['rows'],strict=True):
                    row=d['rows'][j]
                    assert all(row[key]==res[key] for key in ('partner','map','role','env_seeds','seeds0','seeds1','random_spawn','swap_starts'))
                    d['rows'][j]=res
                d['seconds'][i]=run['seconds']
                print(suite,spec['id'],run['seconds'],flush=True)
    for suite,d in data.items():
        d['parent']=d.pop('archive')
        d['archive']=sig;d['redone']=rerun[suite];d['patch']=modified
        d.pop('wall')
        d['updated_seconds']=sum(d['seconds'][i] for i in d['redone'])
        d['direct']=sum(len(r['orders']) for r in d['rows'] if r['map'] in {d['maps'][i]['id'] for i in d['redone']})
        d['eval_patch']=sha(Path(__file__))
        assert changes(ver)==modified and sig==sha(ver/'oj.zip')
        save(R/'logs'/f'R-{suite}.json',d)
if __name__=='__main__':main()
