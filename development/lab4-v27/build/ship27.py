"""Stage an offline, reproducible single-level ZIP. The base and all picked checkpoints are verified."""
from lab27 import *
import io,ast,re,zipfile,shutil,hashlib,argparse
from router27 import POLICIES
def digest(bytestring):return hashlib.sha256(bytestring).hexdigest()
def source(module):
    return (D27/(module+'.py')).read_text(encoding='utf-8-sig').split('\ndef trial(')[0].rstrip()+'\n'
def collect(cfg):
    anchor()
    with zipfile.ZipFile(packed('base'))as z:
        assert not z.testzip()
        files={n:z.read(n)for n in z.namelist()}
    stage={}
    def overlay(n,data):
        if isinstance(data,str):data=data.encode('utf8')
        assert n not in stage,n
        stage[n]=digest(data)
        files[n]=data
    def trained(name,epoch):
        folder=D27/'act'/name
        key='net%d.npz'%epoch
        f=folder/key
        logs=read(folder/('done.json' if (folder/'done.json').exists()else 'current.json'))
        assert sha(f)==logs['checkpoints'][str(epoch)]
        return f.read_bytes()
    def script(mod):overlay(mod+'.py',source(mod))
    entry=files['submission.py'].decode().replace('\r\n','\n')
    assert entry.count('    def act(self, obs):')==1
    if cfg.get('routing'):
        chosen=cfg.get('policies') or POLICIES
        script('pace27')
        weights=D27/'listen27.npz';assert sha(weights)==read(weights.with_suffix('.json'))['model']
        overlay('listen27.npz',weights.read_bytes())
        q=source('router27')
        q=re.sub('(?m)^POLICIES=.*$',lambda _:'POLICIES='+repr(chosen),q)
        q=q.replace("ROOT/'act'/name/('net%d.npz'%epoch)","ROOT/('pace27_%s%d.npz'%(name,epoch))")
        for n,epoch,_ in chosen.values():overlay(f'pace27_{n}{epoch}.npz',trained(n,epoch))
        overlay('router27.py',q)
        entry=entry.replace('import swift26','import router27')
        entry=entry.replace('swift26.play(self, obs, Episode.core26, params)',"router27.play(self, obs, Episode.core26, params, "+str(cfg['routing'])+")")
    if cfg.get('paths'):
        s=source('paths27')
        if cfg['paths']==2:
            s=s.replace("if not required(k)or area(k) not in (2,3):","if area(k) not in (2,3) or len(k.pots)!=2 or len(k.goals)!=1 or len(k.onions)!=1 or len(k.plates)!=1:")
        overlay('paths27.py',s)
        entry=entry.replace('import rivers25\n    return rivers25.choose(e, obs, Episode.prior25)','import paths27\n    return paths27.play(e, obs, Episode.prior25)')
        assert 'return paths27.play('in entry
    dispatch=[]
    if cfg.get('clear'):
        script('clear27')
        dispatch.append('        if self.surface24 is None and not self.k.bridge:\n            import clear27\n            return clear27.play(self, obs, Episode.before27, '+str(cfg['clear'])+')')
    if cfg.get('bridge'):
        script('exchange27')
        chosen=cfg['bridge']
        q=source('bridgegate27')
        q=q.replace("ROOT/'act'/name/('net%d.npz'%epoch)","ROOT/('cross27_%s%d.npz'%(name,epoch))")
        q=re.sub('(?m)^CONFIG=.*$',lambda _:'CONFIG='+repr(chosen),q)
        for n,epoch,_ in chosen.values():overlay(f'cross27_{n}{epoch}.npz',trained(n,epoch))
        overlay('bridgegate27.py',q)
        dispatch.append('        if self.surface24 in '+repr(tuple(chosen))+':\n            import bridgegate27\n            return bridgegate27.play(self, obs, Episode.before27, bridgegate27.CONFIG[self.surface24], '+str(cfg.get('bridge_version',1))+')')
    if dispatch:
        before='    def act(self, obs):\n'+'\n'.join(dispatch)+'\n        return self.before27(obs)\n\n    def before27(self, obs):'
        entry=entry.replace('    def act(self, obs):',before)
    overlay('submission.py',entry)
    return files,stage
def verify(files,stage,full=False):
    modules={n[:-3]for n in files if n.endswith('.py')}
    assert len(files)==len({n.lower()for n in files})<=2000
    assert sum(map(len,files.values()))<=512*(1<<20)
    for name,b in files.items():
        assert Path(name).name==name and name.endswith(('.py','.npz')),name
        if name.endswith('.py'):
            compile(b,name,'exec')
            for node in ast.walk(ast.parse(b)):
                vals=[node.module]if isinstance(node,ast.ImportFrom)else [el.name for el in node.names]if isinstance(node,ast.Import)else []
                for key in vals:
                    top=key.split('.')[0]
                    assert top in modules or top in sys.stdlib_module_names or top=='numpy',(key,name)
        elif name in stage or full:
            with np.load(io.BytesIO(b),allow_pickle=False)as w:
                for k in w.files:
                    u=w[k]
                    assert not u.dtype.hasobject,(name,k)
                    if name in stage and np.issubdtype(u.dtype,np.number):assert np.isfinite(u).all(),(name,k)
def stage(tag,cfg,extract=False):
    assert re.fullmatch('[a-z0-9_]+',tag)and tag not in ('src','base')
    folder=packed(tag).parent;folder.mkdir(exist_ok=True,parents=True)
    files,changes=collect(cfg)
    verify(files,changes)
    out=packed(tag);tmp=ROOT/'temp'/f'package-{tag}.zip'
    with zipfile.ZipFile(tmp,'w')as z:
        for name,data in sorted(files.items()):
            info=zipfile.ZipInfo(name,(2026,12,29,0,0,0))
            info.external_attr=0o100644<<16
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,data,compresslevel=6)
    if out.exists():assert sha(out)==sha(tmp),'immutable candidate changed';tmp.unlink()
    else:tmp.replace(out)
    assert out.stat().st_size<=512*2**20
    with zipfile.ZipFile(out)as z:
        assert z.testzip()is None
        assert all(z.read(n)==v for n,v in files.items())
        if extract and not (folder/'src').exists():z.extractall(folder/'src')
    info=dict(tag=tag,anchor=ANCHOR27,archive=sha(out),size=out.stat().st_size,config=cfg,
              unpacked=sum(map(len,files.values())),count=len(files),build=sha(__file__),
              sources=changes,files={n:digest(b)for n,b in files.items()})
    save(folder/'package.json',info)
    (folder/'SHA256SUMS').write_text(info['archive']+'  oj.zip\n',encoding='ascii')
    print(tag,info['archive'],info['size'],info['unpacked'],info['count'],flush=True)
    return info
def promote(tag):
    info=record(tag);p=packed(tag)
    assert sha(p)==info['archive']and info['anchor']==anchor()
    with zipfile.ZipFile(p)as z:
        files={k:z.read(k)for k in z.namelist()};verify(files,info['sources'],True)
        assert {k:digest(b)for k,b in files.items()}==info['files']
        target=ROOT/'src';target.mkdir(exist_ok=True)
        for n,b in files.items():
            path=target/n
            if path.exists():assert path.read_bytes()==b
            else:path.write_bytes(b)
        assert set(files)=={x.name for x in target.iterdir()if x.is_file()}
    for name in ('oj.zip','package.json','SHA256SUMS'):
        path=ROOT/name
        if path.exists():assert sha(path)==sha(p.parent/name)
        else:shutil.copyfile(p.parent/name,path)
    assert sha(packed('src'))==info['archive']
    print('Promoted',tag,info['archive'],flush=True)
PRESETS={'tanga':dict(routing=2,paths=2,clear=1)}
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--promote',action='store_true');p.add_argument('--extract',action='store_true')
    a=p.parse_args()
    if a.promote:promote(a.tag)
    else:stage(a.tag,PRESETS[a.tag],a.extract)
