"""Rebuild the frozen V25 Harbor entry from completed artifacts and the V24-R archive."""
from lab25 import *
import ast,re
scripts='track25 rail25 arrival25 atrium25 sprout25 terrace25 outlet25 forkact25 public25'.split()
keys='birch2100 birch1800 span1920 deli1440 deli1760 nickel2200 arbor1440 loop1920 chess1920 chess1680 hazel960 hazel2200 loft1680 chapel2160 arrival10'.split()
def build():
    assert archive(B)==ANCHOR
    target=R/'src';target.mkdir(exist_ok=True)
    with zipfile.ZipFile(B/'oj.zip')as z:
        contents={n:z.read(n) for n in z.namelist()}
    sources={};network={}
    def add(p,name=None,strip=False):
        name=name or p.name
        assert name not in contents and p.is_file(),p
        data=p.read_bytes()
        sources[name]=dict(source=p.relative_to(R).as_posix(),sha=sha(p))
        if strip:
            data=data.split(b'\ndef trial(')[0].rstrip()+b'\n'
        contents[name]=data
    for key in scripts:add(D/f'{key}.py',strip=True)
    for key in keys:
        group,ep=re.fullmatch(r'([a-z]+)(\d+)',key).groups()
        if group=='arrival':
            p=D/'arrival/east'/f'net{ep}.npz'
            fit=read(D/'arrival/east/fit.json')
            assert any(str(row['epoch'])==ep and row['sha']==sha(p)for row in fit['history'])
        else:
            p=D/'act'/group/f'net{ep}.npz'
            fit=read(p.parent/'done.json')
            assert fit['checkpoints'][ep]==sha(p)
            network[group]=dict(training=fit['config'],steps=fit['steps'])
        add(p,'fit25_'+key+'.npz')
    for m in [2,7,8]:add(D/f'rail/pond/m{m}.npz',f'rail25_{m}.npz')
    for p in 'slope25 packed25 pick2 stock25 supply25'.split():
        f=R/'self'/f'{p}.py'
        assert sha(f).upper()in (R/'self/HARBOR_SELF_FROZEN.md').read_text(encoding='utf8').upper()
        add(f)
    folder=R/'terrain/release'
    parts=list(folder.glob('*.py'));assert len(parts)==8
    for f in parts:
        assert sha(f)in (folder/'SHA256SUMS').read_text(encoding='utf8').lower()
        add(f)
    parts=[p for p in (R/'rooms/release/agent').iterdir()if p.suffix in ('.py','.npz')];assert len(parts)==12
    for p in parts:add(p)
    def change(name,old,new):
        content=contents[name].decode('utf-8').replace('\r\n','\n')
        assert content.count(old)==1,(name,old)
        contents[name]=content.replace(old,new).encode()
    change('router24.py','move=brigade24.action(e,obs,gate)','import rotor25\n        move=rotor25.action(e,obs,gate,brigade24.action(e,obs,gate))')
    change('submission.py','from cadence24 import Team','import slope25\nfrom slope25 import Team')
    change('submission.py','extra=(cadence24.layout,cadence24.second_layout)','extra=(cadence24.layout,cadence24.second_layout,slope25.workshop)')
    change('submission.py','''    def act(self, obs):
        return router24.control(self, obs, Episode.v22act)''','''    def act(self, obs):
        if self.surface24 is None:
            if self.response.unseen and not self.active and not self.k.bridge:
                import rivers25
                return rivers25.choose(self, obs, Episode.prior25)
            return self.prior25(obs)
        if self.surface24 == 9:
            return self.prior25(obs)
        import public25
        root = self.root24
        return public25.control(self, obs, Episode.prior25,
                                lambda name: root / ("fit25_" + name + ".npz"),
                                lambda m: root / ("rail25_" + str(m) + ".npz"), 1)

    def prior25(self, obs):
        return router24.control(self, obs, Episode.v22act)''')
    models=set(re.findall(r"'([a-z]+\d{2,})'",contents['public25.py'].decode()))
    assert models==set(keys),models.symmetric_difference(keys)
    modules={f[:-3]for f in contents if f.endswith('.py')}
    for name,data in contents.items():
        if not name.endswith('.py'):continue
        compile(data,name,'exec')
        for node in ast.walk(ast.parse(data)):
            imports=([node.module]if isinstance(node,ast.ImportFrom)else [o.name for o in node.names]if isinstance(node,ast.Import)else [])
            for raw in imports:
                top=raw.split('.')[0]
                assert top in modules or top in sys.stdlib_module_names or top=='numpy',(name,raw)
    assert len(contents)<=2000
    assert not {p.name for p in target.iterdir()if p.is_file()}-set(contents)
    out=R/'oj.zip'
    with zipfile.ZipFile(R/'temp/harbor-build.zip','w')as z:
        for name,data in sorted(contents.items()):
            assert Path(name).name==name and name.endswith(('.py','.npz'))
            info=zipfile.ZipInfo(name,(2026,12,27,0,0,0));info.external_attr=0o100644<<16
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,data,compresslevel=6)
            p=target/name
            if p.exists():assert p.read_bytes()==data
            else:p.write_bytes(data)
    if out.exists():assert sha(out)==sha(R/'temp/harbor-build.zip')
    else:(R/'temp/harbor-build.zip').replace(out)
    with zipfile.ZipFile(out)as z:
        assert z.testzip()is None
        assert all(z.read(n)==(target/n).read_bytes()for n in z.namelist())
    assert sum(map(len,contents.values()))<=512*2**20 and out.stat().st_size<=512*2**20
    info=dict(label='V25 Harbor',baseline=ANCHOR,archive=sha(out),size=out.stat().st_size,
            uncompressed=sum(map(len,contents.values())),entry_count=len(contents),
            build=sha(__file__),dependencies=sources,training=network,
            files={n:sha(target/n)for n in sorted(contents)})
    save(R/'logs/harbor-package.json',info)
    (R/'SHA256SUMS').write_text(sha(out)+'  oj.zip\n',encoding='ascii')
    print(info['archive'],info['size'],info['uncompressed'],info['entry_count'],flush=True)
if __name__=='__main__':build()
