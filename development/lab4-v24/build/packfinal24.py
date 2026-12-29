"""Assemble a versioned candidate from an immutable parent plus named, audited policies."""
from lab24 import *
from dynamics import initial
import subprocess,shutil,argparse
def response(target,mix):
    data={};selected={}
    for m,spec in enumerate(public()):
        data['m%d'%m]=np.array(initial(spec,1)['objects'],'u1')
        for name,tag in mix.get(str(m),{}).items():
            g=int(name)
            if not tag:continue
            label=tag.split(':')
            source=int(label[1]) if len(label)>1 else g
            p=D/'react'/f'{label[0]}_{m}_{source}.bin'
            mt=read(p.with_suffix('.json'))
            assert sha(p)==mt['sha'] and mt['base']==ANCHOR,(m,g,p)
            a=np.fromfile(p,'u8,u4,u4')
            assert np.max(a['f1'])<6 and np.all(a['f0'][1:]>a['f0'][:-1])
            suffix=f'{m}_{g}'
            data['k'+suffix]=np.ascontiguousarray(a['f0'])
            data['a'+suffix]=a['f1'].astype('u1')
            data['g'+suffix]=np.array(mt.get('coding',4 if mt['config']['mode']&8 else source),'u1')
            selected[suffix]=dict(tag=tag,base=mt['base'],binary=mt['sha'],entries=len(a),extra=int((a['f0']>>58>0).sum()),source=mt['source'])
    print('response entries',sum(v['entries']for v in selected.values()),flush=True)
    np.savez_compressed(target,**data)
    return selected
def patched():
    v=(R/'base/submission.py').read_text(encoding='utf8')
    def insert(before,after):
        nonlocal v
        assert v.count(before)==1,before
        v=v.replace(before,after)
    insert('from pair22 import Team','from cadence24 import Team')
    insert('import service22, terrain22, conveyor22','import service22, terrain22, conveyor22\nimport router24, lazy25')
    insert('        self.k = kitchen(obs)','        self.k = kitchen(obs)\n        self.root24 = agent.root24\n        self.surface24 = agent.maps24.get(tuple(map(tuple,obs["objects"])))')
    insert('    def act(self, obs):','    def act(self, obs):\n        return router24.control(self, obs, Episode.v22act)\n\n    def v22act(self, obs):')
    insert('        root = Path(artifact_dir)','        root = Path(artifact_dir)\n        self.root24 = root\n        self.maps24 = router24.layout(root / "response24.npz")')
    insert('        self.bonus = load_library(root / "extra10.npz")','        self.bonus = load_library(root / "extra10.npz")\n        self.shortcuts24 = load_library(root / "shortcuts24.npz")')
    hook='                self.plan = sync12.improve(self.k, encode(self.k, obs), self.plan, extra)'
    insert(hook,hook+'\n            extra = agent.shortcuts24.get(board)\n            if extra:\n                self.plan = routes10.improve(self.k, encode(self.k, obs), self.plan, extra)')
    insert("service22.load(root", "lazy25.service(root")
    insert("play19.load(root", "lazy25.policy(root")
    insert('    def act_batch(self, observations):', '    def act_batch(self, observations):\n        import lifetime25\n        import cadence24\n        return lifetime25.call(Agent._each24,self,observations,extra=(cadence24.layout,cadence24.second_layout))\n\n    def _each24(self, observations):')
    insert('    def act(self, obs):', '        import lifetime25\n        lifetime25.prepare(self)\n\n    def act(self, obs):')
    return v
def include(src,files):
    for p in files:
        assert p.name not in src,(p,src[p.name])
        src[p.name]=p
def build(out,config,freeze_zip=True):
    assert freeze(R/'base')==ANCHOR
    out=out.resolve()
    assert out==R or (R in out.parents and out!=R/'base' and R/'base' not in out.parents)
    src=out/'src'
    src.mkdir(exist_ok=True,parents=True)
    files={n:R/'base'/n for n in (R/'base/manifest.txt').read_text(encoding='utf-8-sig').splitlines()if n and n!='submission.py'}
    include(files,[D/p for p in ('router24.py','identify24.py','identify24.npz','tracker24.py','decide24.py','pilot24.py','respond24.py','sense24.py','sense24.npz','likelihood24.py','likelihood24.npz')])
    include(files,[R/'bridge/release'/p for p in ('stove24.py','stove24.npz','circuit24.py','circuit24.npz','ferry24.py')])
    include(files,[R/'team/release'/p for p in ('crossing24.py','lastcall24.py')])
    include(files,[D/'double/trial2/shortcuts24.npz',D/'tray24.py',D/'flight24.py',D/'profile24.npz',D/'evidence24.py',D/'evidence24.npz',D/'specialist24.py'])
    include(files,[R/'multi/standalone/agent'/p for p in ('lane24.py','novel.npz')])
    include(files,[R/'newself/release/early24.py',R/'newself/release/cadence24.py',R/'rooms/release/agent/brigade24.py',D/'exit24.py'])
    include(files,[D/p for p in ('beacon24.py','beacon24.npz','turn24.py','roam24.py','river24.py','road24.py','spare24.py')])
    include(files,[R/'unseen/release'/p for p in ('freight24.py','station24.py','united24.py')])
    include(files,[R/'unseen/next25'/p for p in ('express25.py','lazy25.py','aisle25.py','rapid25.py','carriage25.py','lifetime25.py')])
    include(files,[D/'rack24.py',D/'bridgepg24.py',R/'rooms/supper/agent/tureen24.py',R/'rooms/supper/agent/banquet24.npz'])
    include(files,[D/'option25.py',D/'nets/cooks25.npz'])
    for filepath in (D/'final24').glob("*.py"):files[filepath.name]=filepath
    for n,p in files.items():
        assert p.is_file()
        if not(src/n).is_file() or sha(src/n)!=sha(p):shutil.copyfile(p,src/n)
    model=response(src/'response24.npz',read(config))
    from routetest25 import validate
    validate(src,model)
    with np.load(src/'cooks25.npz',allow_pickle=False)as nets:
        for name in ('cross500','market600','piers800'):
            for c,shape in zip('AaBbCc',((224,80),(80,),(80,48),(48,),(48,10),(10,))):
                p=nets[name+'_'+c]
                assert p.shape==shape and np.isfinite(p).all()
    (src/'submission.py').write_text(patched(),encoding='utf8',newline='\n')
    batch=sorted([*files,'submission.py','response24.npz'])
    (src/'manifest.txt').write_text('\n'.join(batch)+'\n',encoding='utf8',newline='\n')
    for k in ('freeze.py','verify.py'):shutil.copyfile(R/'base'/k,src/k)
    if out!=R:shutil.copyfile(R/'public-maps.json',out/'public-maps.json')
    for k in ('__init__.py','engine.py','common.py','maps.py'):
        (src/'arena').mkdir(exist_ok=True)
        shutil.copyfile(legacy.Q/'src/arena'/k,src/'arena'/k)
    fingerprints={n:sha(src/n)for n in batch}
    size=sum((src/n).stat().st_size for n in batch)
    for n in batch:
        if n.endswith('.py'):compile((src/n).read_bytes(),n,'exec')
    assert size<512*1024*1024
    cfg=dict(base=ANCHOR,files=fingerprints,tables=model,config=read(config),generator=sha(__file__),expanded=size)
    if freeze_zip:
        status=subprocess.run([sys.executable,'-B','-E',str(src/'freeze.py')],check=True,capture_output=True)
        with zipfile.ZipFile(out/'oj.zip')as z:
            assert z.namelist()==batch and not z.testzip()
        cfg.update(archive=freeze(src),compressed=(out/'oj.zip').stat().st_size)
    save(out/'logs/integration.json',cfg)
    print(out,len(batch),size,cfg.get('compressed'),cfg.get('archive'),flush=True)
    return cfg
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('out');q.add_argument('--mix',default='iota');q.add_argument('--nozip',action='store_true')
    c=q.parse_args()
    build(R/c.out,D/(c.mix+'.json'),not c.nozip)

