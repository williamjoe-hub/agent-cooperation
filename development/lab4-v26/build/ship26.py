"""Assemble a candidate offline, verify dependencies, and create a reproducible ZIP."""
from lab25 import *
import io,ast,re,argparse,shutil
ENTRY='''    def act(self, obs):
        root = self.root24
        if self.surface24 is None:
            if self.response.unseen and self.k.bridge:
                import dockplus26
                return dockplus26.choose(self, obs, Episode.prior25,
                    lambda key: root / ("inlet26_" + key + ".npz"), 2)
            if self.response.unseen and not self.active and not self.k.bridge:
                import connected26
                from work13 import area
                if area(self.k) in (2,):
                    return connected26.choose(self, obs, own_prior26)
                return own_prior26(self, obs)
            return self.prior25(obs)
        if self.surface24 == 9:
            import chamber26
            return chamber26.control(self, obs, Episode.prior25)
        if self.surface24 == 6:
            import public25
            return public25.control(self, obs, Episode.prior25,
                lambda name: root / ("fit25_" + name + ".npz"),
                lambda m: root / ("rail25_" + str(m) + ".npz"), 1)
        import march26
        return march26.control(self, obs, Episode.prior25,
            lambda name: root / ("fit25_" + name + ".npz"),
            lambda m: root / ("rail25_" + str(m) + ".npz"),
            lambda tag: root / ("rail26_" + tag + ".npz"), 1)

'''
def stage(tag,public_code='march26',room='release/agent',team='release26b',terrain='release2',delay=40,entry=ENTRY,extra=None):
    assert archive(B)==ANCHOR
    assert re.fullmatch(r'[a-z0-9_]+',tag)
    folder=R/'variants'/tag
    target=folder/'src'
    target.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(B/'oj.zip') as z:
        content={n:z.read(n)for n in z.namelist()}
    sources={}
    def add(p,name=None,data=None):
        p=Path(p);name=name or p.name
        assert p.is_file()and name not in sources,p
        sources[name]=dict(path=p.relative_to(R).as_posix(),sha=sha(p))
        content[name]=p.read_bytes()if data is None else data
    def script(key,name=None):
        p=D/f'{key}.py'
        data=p.read_bytes().replace(b'\r\n',b'\n').split(b'\ndef trial(')[0].rstrip()+b'\n'
        if key=='bay26':data=data.split(b'\ndef control(')[0]
        if key=='dockplus26':
            data=data.replace(b'bad<max(3,t*.105)',b'bad<max(4,t*.105)')
            data=b'\n'.join(x for x in data.split(b'\n') if b'e.debug26=' not in x and b'e.hits26='not in x)
        add(p,name,data)
    def adjust(name,s):
        content[name]=s.encode('utf8')
    def get(name):
        return content[name].decode('utf-8').replace('\r\n','\n')
    def net(key,name=None):
        group,tick=re.fullmatch(r'([a-z]+)(\d+)',key).groups()
        p=D/'act'/group/f'net{tick}.npz'
        if (p.parent/'done.json').exists():
            assert read(p.parent/'done.json')['checkpoints'][tick]==sha(p),p
        add(p,name or 'fit25_'+key+'.npz')
    for f,count in [(R/'rooms'/room,13),(R/'terrain'/terrain,3),(R/'self'/team,7)]:
        paths=[p for p in f.iterdir()if p.suffix in ('.py','.npz')]
        assert len(paths)==count,(f,len(paths))
        for p in paths:add(p)
    for key in 'vigil26 winch26 catch26 bay26 tell26 dockplus26'.split():script(key)
    script(public_code,'march26.py')
    keys=set(re.findall(r"'([a-z]+\d{3,})'",get('march26.py')))
    for key in sorted(keys):
        if 'fit25_'+key+'.npz'not in content:net(key)
    for m,keys in [(1,['turnstile']),(3,['xright','xleft']),(8,['silo','silo1'])]:
        for key in keys:
            p=D/'rail'/key/f'm{m}.npz'
            with np.load(p,allow_pickle=False)as f:
                s=io.BytesIO();np.savez_compressed(s,keys=f['keys'],actions=f['actions'])
                add(p,'rail26_'+key+'.npz',s.getvalue())
    for key,tick in [('stock',2400),('dish',480)]:
        p=D/'act/tide26'/f'net{tick}.npz'
        assert read(p.parent/'done.json')['checkpoints'][str(tick)]==sha(p)
        add(p,'inlet26_'+key+'.npz')
    add(D/'tell/tell26.npz','inlet26_tell.npz')
    s=get('submission.py').replace('from slope25 import Team','from selfanchor26 import Team')
    s=s[:s.index('    def act(self, obs):')]+entry+s[s.index('    def prior25(self, obs):'):]
    s=s.replace('class Episode:', '''def own_prior26(e, obs):
    import rivers25
    return rivers25.choose(e, obs, Episode.prior25)


class Episode:''')
    adjust('submission.py',s)
    s=get('lifetime25.py')
    assert s.count('        discard(agent, extra)')==2
    adjust('lifetime25.py',s.replace('        discard(agent, extra)',f'        if len(observations) and observations[0]["step"] >= {delay}:\n            discard(agent, extra)'))
    if extra:extra(add,script,net,get,adjust,content)
    modules={f[:-3]for f in content if f.endswith('.py')}
    for name,data in content.items():
        assert Path(name).name==name and name.endswith(('.py','.npz')),name
        if name.endswith('.npz'):
            if name in sources:
                with np.load(io.BytesIO(data),allow_pickle=False)as f:
                    for k in f.files:assert not f[k].dtype.hasobject
            continue
        compile(data,name,'exec')
        for node in ast.walk(ast.parse(data)):
            imports=([node.module]if isinstance(node,ast.ImportFrom)else [o.name for o in node.names]if isinstance(node,ast.Import)else [])
            for raw in imports:
                top=raw.split('.')[0]
                assert top in modules or top in sys.stdlib_module_names or top=='numpy',(name,raw)
    assert len(content)<=2000 and sum(map(len,content.values()))<=512*2**20
    assert not {p.name for p in target.iterdir()if p.is_file()}-set(content)
    out=folder/'oj.zip';tmp=R/'temp'/f'assemble-{tag}.zip'
    with zipfile.ZipFile(tmp,'w')as z:
        for name,data in sorted(content.items()):
            info=zipfile.ZipInfo(name,(2026,12,28,0,0,0));info.external_attr=0o100644<<16
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,data,compresslevel=6)
            p=target/name
            if p.exists():assert p.read_bytes()==data,name
            elif name not in sources and (B/name).is_file() and (B/name).read_bytes()==data:shutil.copyfile(B/name,p)
            else:p.write_bytes(data)
    if out.exists():assert sha(out)==sha(tmp);tmp.unlink()
    else:tmp.replace(out)
    with zipfile.ZipFile(out)as z:assert z.testzip()is None
    assert out.stat().st_size<=512*2**20
    info=dict(tag=tag,anchor=ANCHOR,archive=archive(target),size=out.stat().st_size,
        unpacked=sum(map(len,content.values())),count=len(content),build=sha(__file__),
        sources=sources,files={n:sha(target/n)for n in sorted(content)})
    save(folder/'package.json',info)
    (folder/'SHA256SUMS').write_text(info['archive']+'  oj.zip\n',encoding='ascii')
    print(tag,info['archive'],info['size'],info['unpacked'],info['count'],flush=True)
def promote(tag):
    folder=R/'variants'/tag
    info=read(folder/'package.json')
    assert archive(folder/'src')==info['archive']
    assert not (R/'oj.zip').exists()and not(R/'src').exists()
    shutil.copytree(folder/'src',R/'src')
    for name in ('oj.zip','SHA256SUMS','package.json'):shutil.copyfile(folder/name,R/name)
    assert archive(R/'src')==info['archive']
    print('Verified',tag,info['archive'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--promote',action='store_true')
    a=p.parse_args()
    (promote if a.promote else stage)(a.tag)

