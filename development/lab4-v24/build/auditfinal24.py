"""Read-only archive identity, complete paired scoring, and single-logical-CPU QA."""
from lab24 import *
from pathlib import PurePosixPath
import argparse,tempfile,platform
FINAL='f048c3d69c3196b340e9fc383ff8e0b19967b047c8074b348ee1e7763a23b357'
SUITES=['flight','mirror','dawn','learn','mixed']
def verify():
    assert freeze(R/'base')==ANCHOR
    assert freeze(R/'src')==FINAL
    cfg=read(R/'logs/integration.json')
    assert cfg['base']==ANCHOR and cfg['archive']==FINAL
    p=R/'oj.zip'
    with zipfile.ZipFile(p)as z:
        assert not z.testzip()
        assert z.namelist()==sorted(cfg['files'])
        assert 'submission.py'in z.namelist() and len(z.namelist())<=2000
        assert len({n.casefold()for n in z.namelist()})==len(z.namelist())
        for n,d in cfg['files'].items():
            assert n==PurePosixPath(n).name and n.endswith(('.py','.npz','.json','.npy','.dat','.txt','.bin'))
            assert hashlib.sha256(z.read(n)).hexdigest()==d
            if n.endswith('.py'):compile(z.read(n),n,'exec')
        assert sum(x.file_size for x in z.infolist())==cfg['expanded']<512*1024*1024
        assert p.stat().st_size==cfg['compressed']<512*1024*1024
    assert sha(R/'src/cooks25.npz')==read(D/'nets/cooks25.json')['sha']
    assert sum(t['entries']for t in cfg['tables'].values())==14431976
    detail=dict(base=ANCHOR,archive=FINAL,files=len(cfg['files']),compressed=cfg['compressed'],expanded=cfg['expanded'],
           experts=read(D/'nets/cooks25.json')['models'],python=platform.python_version(),numpy=np.__version__)
    save(R/'logs/archive-check.json',detail)
    print('verified',FINAL,detail['files'],detail['expanded'],flush=True)
def design(name):
    if name=='dawn':import dawn24 as cfg
    else:import design24 as cfg
    return cfg
def cache_rows(name):
    d=design(name);metadata=d.meta(name)
    script=D/('dawnbench24.py'if name=='dawn'else'assay24.py')
    fp=dict(archive=FINAL,script=sha(script),keep='all',**metadata)
    sig=hashlib.sha256(json.dumps(fp,sort_keys=True).encode()).hexdigest()
    root=D/'cache'/sig[:20]
    report=R/'logs'/('src-'+name+'.json')
    if report.exists():
        result=read(report)
        assert result['archive']==FINAL
        return metadata,[(i,[row for row in result['rows'] if row['map']==spec['id']])for i,spec in enumerate(metadata['maps'])]
    ready=[]
    for i in range(20):
        p=root/f'{i}.json'
        if not p.is_file():continue
        result=read(p)
        assert result['sig']==sig and result['idx']==i
        ready.append((i,result['rows']))
    return metadata,ready
def progress():
    for suite in SUITES:
        cfg,ready=cache_rows(suite)
        ref=read(R/'logs'/f'base-{suite}.json')
        assert ref['archive']==ANCHOR
        scores={};n=0;longest=0
        for i,rows in ready:
            key=cfg['maps'][i]['id']
            part=[r for r in ref['rows']if r['map']==key]
            assert len(part)==len(rows)
            for a,b in zip(part,rows):
                assert all(a[k]==b[k]for k in ('seeds0','seeds1','role','partner','map'))
                n+=16;longest=max(longest,b['max_batch_seconds'])
            scores[i]=sum(sum(r['orders'])for r in rows)-sum(sum(r['orders'])for r in part)
        print(suite,len(ready),n,sum(scores.values()),round(longest,3),scores,flush=True)
def isolate(keys):
    from allow24 import guard
    from cold import N,HORIZON,LIMITS
    src=V/'build/runtime6/check.py'
    spec=importlib.util.spec_from_file_location('isolated',src)
    h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
    report=R/'logs/isolated.json'
    stats=read(report)if report.exists()else dict(archive=FINAL,harness=sha(src),limits=LIMITS,samples={})
    assert stats['archive']==FINAL==sha(R/'oj.zip') and stats['harness']==sha(src)
    with tempfile.TemporaryDirectory(dir=R/'temp')as tmp:
        with zipfile.ZipFile(R/'oj.zip')as z:z.extractall(tmp)
        for key in keys:
            if key in stats['samples']:continue
            name,which,j=key.split('/')
            which=int(which)
            cfg,ready=cache_rows(name)
            designbook=design(name)
            m=cfg['maps'][which]
            if which not in dict(ready):continue
            rows=dict(ready)[which]
            if j=='slow':j=max(range(len(rows)),key=lambda a:rows[a]['max_batch_seconds'])
            elif j=='total':j=max(range(len(rows)),key=lambda a:rows[a]['act_seconds'])
            else:j=int(j)
            row=rows[j]
            def peer(r,side):
                n=r['partner'];seeds=r[f'seeds{side}'].copy()
                if n in designbook.NAMES:
                    a=designbook.peer(n)
                    a.reset(seeds,side)
                else:a=designbook.opponent(n,which,seeds,side)
                return a.act_batch
            h.partner=peer
            guard(2630)
            snap=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
            data=h.replay(Path(tmp).resolve(),(name,snap,m,row,['max_batch_seconds','act_seconds','init_seconds']),400,os.environ.copy())
            assert data['orders_verified'] and data['orders']==row['orders']
            data['map_index']=which;data['row_index']=j
            stats['samples'][key]=data
            save(report,stats)
            print('checked',key,round(data['wall']['batch'],3),round(data['wall']['condition'],3),round(data['peak_working_set_mib']),data['alerts'],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['archive','progress','isolate'])
    parser.add_argument('keys',nargs='*')
    p=parser.parse_args()
    if p.action=='archive':verify()
    elif p.action=='progress':progress()
    else:isolate(p.keys)

