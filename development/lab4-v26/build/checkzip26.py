"""Read-only verification of both submitted layouts and their provenance."""
from lab25 import *
from zipfile import ZipFile
import ast, io, re, hashlib
def check(root):
    p=root/'oj.zip'
    meta=read(root/'package.json')
    detail=root/'src'
    h=sha(p)
    assert h==meta['archive']==(root/'SHA256SUMS').read_text().split()[0]
    assert meta['anchor']==ANCHOR==sha(H/'oj.zip')==sha(B/'oj.zip')
    assert p.stat().st_size==meta['size']<=512*1024*1024
    assert all(sha(detail/n)==sig for n,sig in meta['files'].items())
    assert {f.name for f in detail.iterdir()}==set(meta['files'])
    stat=Counter(); arrays=0;package=set()
    with ZipFile(p)as z:
        names=z.namelist()
        assert 'submission.py'in names and len(names)==len(set(names))==meta['count']<=2000
        assert len({n.casefold()for n in names})==len(names)
        assert set(names)==set(meta['files'])
        uncompressed=sum(x.file_size for x in z.infolist())
        assert uncompressed==meta['unpacked']<=512*1024*1024
        for n in names:
            assert re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_\.]*\.(?:py|npz)',n),n
            assert not z.getinfo(n).is_dir()
            kind=n.split('.')[-1];stat[kind]+=1
            data=z.read(n)
            assert hashlib.sha256(data).hexdigest()==meta['files'][n]
            if kind=='py':
                compile(data,n,'exec')
                for node in ast.walk(ast.parse(data)):
                    if isinstance(node,ast.ImportFrom):package.add(node.module.split('.')[0])
                    if isinstance(node,ast.Import):package.update(m.name.split('.')[0]for m in node.names)
            else:
                with np.load(io.BytesIO(data),allow_pickle=False)as f:
                    for key in f.files:
                        a=f[key]
                        assert not a.dtype.hasobject
                        if a.dtype.kind in 'fc':assert np.isfinite(a).all(),(n,key)
                        arrays+=1
    external=package-{p[:-3]for p in names if p.endswith('.py')}-sys.stdlib_module_names
    assert external<= {'numpy'}
    return dict(tag=meta['tag'],archive=h,compressed=p.stat().st_size,uncompressed=uncompressed,
             files=len(names),kinds=dict(stat),arrays=arrays,external=sorted(external),numpy=np.__version__)
def verify():
    b=R/'variants/beacon';s=R/'variants/summit'
    before=(b/'src/submission.py').read_text(encoding='utf8')
    after=(s/'src/submission.py').read_text(encoding='utf8')
    before=before.split('    def act(self, obs):')[1].split('        import march26')[0]
    after=after.split('    def core26(self, obs):')[1].split('        import march26')[0]
    assert before==after
    x,y=[read(f/'package.json')['files']for f in [b,s]]
    changes=set(n for n in x if x[n]!=y.get(n))|set(y).difference(x)
    assert all(n in ['submission.py','march26.py','swift26.py','signal26.py']or n.startswith('fit25_')for n in changes)
    assert all(sha(D/(k+'.py'))==digest for k,digest in read(s/'freeze.json')['source'].items())
    assert all(sha(R/addr['path'])==addr['sha']for addr in read(s/'package.json')['sources'].values())
    for f in [s,b]:
        q=check(f)
        if f==s:q.update(transfer_dispatch_identical=True, public_changes=sorted(changes))
        save(R/'logs'/(q['tag']+'-files26.json'),q)
        print({k:v for k,v in q.items()if k!='public_changes'},flush=True)
if __name__=='__main__':verify()
