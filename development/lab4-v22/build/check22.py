"""Cross-check the two exports against observations, new layouts and hashes."""
from lab22 import *
F=R/'revised'
def exercise():
    hashes=[freeze(path)for path in (R/'base',R/'src',F/'src')]
    assert len(set(hashes))==3
    for directory,h in zip([R,F],hashes[1:]):
        t=read(directory/'logs/integration.json')
        assert h==read(directory/'logs/verify.json')['archive_sha256']==t['archive']
        with zipfile.ZipFile(directory/'oj.zip')as z:
            assert z.testzip()is None and t['expanded']==sum(f.file_size for f in z.infolist())
            assert all(x<512*1024**2 for x in (t['expanded'],t['compressed']))
            assert t['compressed']==(directory/'oj.zip').stat().st_size
            assert t['files']==len(z.namelist())<=2000
            for entry in z.namelist():
                assert Path(entry).name==entry and Path(entry).suffix in ('.py','.npz')
                assert sha(directory/'src'/entry)==t['hashes'][entry]
                if entry.endswith('.npz'):
                    with np.load(directory/'src'/entry,allow_pickle=False) as bank:
                        for key in bank:
                            a=bank[key]
                            assert not a.dtype.hasobject
                            if a.dtype.kind=='f':assert np.isfinite(a).all()
    diff=read(F/'logs/integration.json')
    assert diff['prior']==hashes[1]
    assert set(diff['changed'])=={'service22.py','single22.py','single22.npz','submission.py'}
    boards={public()[m]['id']for m in diff['boards']}
    totals={}
    for suite in ('fresh','mix'):
        data=[read(R/'logs'/f'{ver}-{suite}.json') for ver in ('base','src','revised')]
        assert [x['archive']for x in data]==hashes
        assert data[0]['maps']==data[1]['maps']==data[2]['maps']
        for row in data:
            assert len(row['rows'])==120 and all(len(e['orders'])==16 for e in row['rows'])
        unchanged=0
        for a,b,c in zip(*(x['rows']for x in data),strict=True):
            assert all(a[k]==b[k]==c[k]for k in ('role','partner','map','env_seeds','seeds0','seeds1','random_spawn','swap_starts'))
            if a['map'] not in boards:
                assert b['orders']==c['orders']
                unchanged+=16
            if a['role']==-1 and a['split']=='public':assert a['orders']==c['orders']
        assert unchanged==1584
        totals[suite]=dict(n=1920,unmodified=unchanged,modified=1920-unchanged)
    checked={}
    for tag in ('hold','outside','rooms'):
        a,b=[read(R/'logs'/f'{tag}-{ver}.json')for ver in ('base','src')]
        assert a['archive']==hashes[0]and b['archive']==hashes[1]and a['maps']==b['maps']
        assert all(tuple(m['grid'])not in {tuple(p['grid'])for p in public()}for m in a['maps'])
        checked[tag]=read(R/'logs'/f'{tag}.json')['all']
    for tag in ('pg','unseen-pg'):
        row=read(F/'logs'/f'{tag}.json')
        assert row['archive']==hashes[2]and row['base']==hashes[0]
        checked[tag]=row['summary']['all']
    saved=dict(base=hashes[0],first=hashes[1],archive=hashes[2],suites=totals,checks=checked)
    save(F/'logs/audit.json',saved)
    print(saved)
    selected=R/'release'
    sig=freeze(selected/'src')
    assert sig==read(selected/'logs/verify.json')['archive_sha256']
    assert sig==read(selected/'logs/integration.json')['archive']
    for suite in ('fresh','mix'):
        old=read(R/'logs'/f'revised-{suite}.json')
        source=read(R/'logs'/f'src-{suite}.json')
        now=read(R/'logs'/f'release-{suite}.json')
        assert now['archive']==sig and now['other_archive']==old['archive']
        for idx,(a,b,c) in enumerate(zip(now['rows'],old['rows'],source['rows'],strict=True)):
            assert a['orders']==(c['orders']if idx<7 else b['orders'])
    for tag in ('pg','unseen-pg'):
        row=read(selected/'logs'/f'{tag}.json')
        assert row['archive']==sig and row['base']==hashes[0]
        checked[tag]=row['summary']['all']
    save(selected/'logs/audit.json',dict(saved,archive=sig,prior=hashes[2],checks=checked))

if __name__=='__main__':exercise()
