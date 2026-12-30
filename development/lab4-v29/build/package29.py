"""Construct and verify a deterministic inference-only archive from the preserved Gale release."""
from common29 import *
import zipfile,io,re,ast
from recipes29 import RECIPES

class Bundle:
    def __init__(self,tag,options):
        self.tag=tag
        self.options=options
        self.origin={}
        self.training={}
        path=BASE/'oj.zip'
        assert sha(path)==GALE
        with zipfile.ZipFile(path)as z:
            assert z.testzip()is None
            self.files={n:z.read(n) for n in z.namelist()}
        self.before={k:inbytes(v)for k,v in self.files.items()}
        assert self.before==read(BASE/'package.json')['files']
    def put(self,name,path):
        data=path.read_bytes()
        self.files[name]=data
        self.origin[name]=[path.relative_to(TOP).as_posix(),inbytes(data)]
    def code(self,*names):
        for name in names:
            key=name+'.py'
            self.put(key,BUILD/key)
    def replace(self,name,a,b):
        data=self.files[name].decode('utf8')
        assert data.count(a)==1,(name,a[:60])
        self.files[name]=data.replace(a,b).encode('utf8')
    def trained(self,label,name=None):
        tag=label.rstrip('0123456789')
        step=label[len(tag):]
        self.net(tag,step,name or 'coral27_'+label+'.npz')
    def net(self,tag,step,name):
        folder=BUILD/'nets'/tag
        chosen=folder/f'net{step}.npz'
        log=folder/'done.json' if (folder/'done.json').exists()else folder/'current.json'
        meta=read(log)
        assert sha(chosen)==meta['checkpoints'][str(step)]
        self.training[name]=dict(log=log.relative_to(TOP).as_posix(),step=int(step),checkpoint=sha(chosen),config=meta['config'])
        self.put(name,chosen)
    def table(self,m,tag):
        path=BUILD/'rail'/tag/f'm{m}.npz'
        if not path.exists():path=OLDB/'rail'/tag/f'm{m}.npz'
        meta=read(path.with_suffix('.json'))
        assert meta['digest']==sha(path)
        with np.load(path,allow_pickle=False)as f:
            keys=f['keys'];actions=f['actions']
        assert np.all(keys[1:]>keys[:-1]) and actions.min()>=0 and actions.max()<=5
        body=io.BytesIO()
        np.savez_compressed(body,keys=keys,actions=actions)
        name=f'turn29_{tag}_{m}.npz'
        self.files[name]=body.getvalue()
        self.origin[name]=[path.relative_to(TOP).as_posix(),sha(path)]
    def apply(self):
        cfg=self.options
        if cfg.get('anchors'):
            art=BUILD/'openings'/'anchors29.npz'
            assert read(art.with_suffix('.json'))['archive']==sha(art)
            self.put('anchors29.npz',art)
            key='        self.shortcuts24 = load_library(root / "shortcuts24.npz")'
            self.replace('submission.py',key,key+'\n        self.anchors29 = load_library(root / "anchors29.npz")')
            key='        import lifetime25\n        lifetime25.prepare(self)'
            self.replace('submission.py',key,'            extra = agent.anchors29.get(board)\n            if extra:\n                self.plan = routes10.improve(self.k, encode(self.k, obs), self.plan, extra)\n\n'+key)
        if cfg.get('handoff'):
            self.code('shelf29')
            self.replace('dockplus26.py','from bay26 import Bay,arrangement','from bay26 import arrangement\nfrom shelf29 import Quay as Bay')
            for model,source in zip(cfg['handoff'],('stock','dish')):
                self.trained(model,f'inlet26_{source}.npz')
        if cfg.get('layouts'):
            self.code('history29','route29','journey29')
            for name,view,mode in cfg['layouts'].values():
                if not name.startswith(('lighthouse','violet','saddle')):self.trained(name)
            self.replace('submission.py','import tides27\n            return tides27.play(self, obs, Episode.next27_0, coral27.CONFIG)',
                  'import journey29\n            return journey29.play(self, obs, Episode.next27_0, coral27.CONFIG, '+repr(cfg['layouts'])+')')
        if cfg.get('joint'):
            self.code('joint29')
            self.replace('journey29.py','from route29 import Pilot,values','from route29 import Pilot,values\nimport joint29')
            self.replace('journey29.py','fn=values if len(x)==896','fn=joint29.values if len(x)==1152 else values if len(x)==896')
            self.replace('journey29.py','        self.actor=cls(e.k,z,e.role)','        if self.name in '+repr(tuple(cfg['joint']))+':cls=joint29.Planner\n        self.actor=cls(e.k,z,e.role)')
        if cfg.get('profile'):
            self.code('tempo29','profile29')
            for n in range(3):
                self.put(f'tempo29_floor{n}.npz',BUILD/'habits'/f'floor{n}.npz')
            self.replace('submission.py','import journey29\n            return journey29.play','import profile29\n            return profile29.play')
        if cfg.get('menu'):
            assert cfg['layouts']
            self.code('menu29')
            self.replace('menu29.py','OPTIONS={}','OPTIONS='+repr(cfg['menu']))
            self.replace('journey29.py','from route29 import Pilot,values','from route29 import Pilot,values\nimport menu29')
            self.replace('journey29.py','        self.actor=cls(e.k,z,e.role)','        if self.name in menu29.OPTIONS:cls=menu29.Scored\n        self.actor=cls(e.k,z,e.role)')
            self.replace('journey29.py','        self.last=act(a,z,t,self.policy,self.view)','        if isinstance(a,menu29.Scored):self.last=menu29.act(a,z,t,self.policy,self.view,menu29.OPTIONS[self.name])\n        else:self.last=act(a,z,t,self.policy,self.view)')
            for label,(name,mul,slope) in cfg['menu'].items():
                self.trained(name,'menu29_'+name+'.npz')
                key='coral27_'+label+'.npz'
                assert inbytes(self.files[key])==read(BUILD/'nets'/name.rstrip('0123456789')/'current.json')['teacher']
        if any(mode>=15 for name,view,mode in cfg.get('layouts',{}).values()):
            assert cfg['profile']
            self.code('peroption29')
            self.replace('profile29.py','        if v==7:return','        if v>=15:\n            from peroption29 import admit\n            return admit(v,t,a,u,r,l,max(w.ll))\n        if v==7:return')
            self.replace('profile29.py','or spec[2] in (3,4,8,9,11,12,14):','or spec[2] in (3,4,8,9,11,12,14) or spec[2]>=15:')
        if cfg.get('opener'):
            self.code('history29','launch29')
            self.replace('launch29.py','SETTINGS={}','SETTINGS='+repr(cfg['opener']))
            for m,(name,*args) in cfg['opener'].items():
                if name!='anchor':
                    self.trained(name,'pilot29_'+name+'.npz')
            if cfg.get('advance'):
                self.code('onward29')
                self.replace('launch29.py','else:ctor=Room if self.m==9 else Hall','elif self.m in '+repr(tuple(cfg['advance']))+':\n            import onward29\n            ctor=onward29.Room if self.m==9 else onward29.Hall\n        else:ctor=Room if self.m==9 else Hall')
            self.replace('router27.py',"if not hasattr(e,'forecast26'):e.forecast26=Course(e,encode(e.k,o))",
                "if not hasattr(e,'forecast26'):\n        from launch29 import Pioneer,SETTINGS\n        z=encode(e.k,o)\n        cfg=SETTINGS.get(e.surface24)\n        e.forecast26=Pioneer(e,z,cfg) if cfg else Course(e,z)")
        if cfg.get('pantry'):
            assert all(m in cfg['advance']for m in cfg['pantry'])
            self.code('pantry29')
            self.replace('pantry29.py','MODES={}','MODES='+repr(cfg['pantry']))
            self.replace('launch29.py','            import onward29','            import onward29,pantry29')
            self.replace('launch29.py','else onward29.Hall','else pantry29.Pantry if self.m in pantry29.MODES else onward29.Hall')
        if cfg.get('steering'):
            self.code('lanes29')
            self.replace('lanes29.py','OPTIONS={}','OPTIONS='+repr(cfg['steering']))
            for m,(tag,mode,level) in cfg['steering'].items():
                self.trained(tag,'steer29_'+tag+'.npz')
            if any(m not in cfg.get('opener',{})for m in cfg['steering']):
                self.replace('router27.py','from forkact25 import choose','from lanes29 import choose')
            if set(cfg.get('opener',{}))&set(cfg['steering']):
                self.replace('launch29.py','from forkact25 import choose','from lanes29 import choose')
        if cfg.get('schedule'):
            self.code('onward29','arrange29')
            key='        if tag==\'anchor\':ctor=Tower if self.m==9 else Orbit'
            self.replace('launch29.py',key,'        if self.m in '+repr(tuple(cfg['schedule']))+':\n            import arrange29\n            ctor=arrange29.Room if self.m==9 else arrange29.Hall\n        elif'+key.split('if',1)[1])
        if cfg.get('trial'):
            assert all(m in cfg['schedule']for m in cfg['trial'])
            assert not set(cfg.get('steering',{})).intersection(cfg['trial'])
            self.code('trials29')
            self.replace('trials29.py','OPTIONS={}','OPTIONS='+repr(cfg['trial']))
            for m,(tag,cutoff,slope) in cfg['trial'].items():
                assert read(BUILD/'nets'/tag.rstrip('0123456789')/'current.json')['config']['actor']==cfg['opener'][m][0]
                self.trained(tag,'trial29_'+tag+'.npz')
            fn='lanes29' if set(cfg.get('opener',{}))&set(cfg.get('steering',{}))else 'forkact25'
            if fn!='forkact25':self.replace('trials29.py','from forkact25 import choose as default','from lanes29 import choose as default')
            self.replace('launch29.py','from '+fn+' import choose','from trials29 import choose')
        if any(spec[3]>=11 for spec in cfg.get('opener',{}).values()):
            self.replace('launch29.py','    if form==10:return p>.63','    if form==10:return p>.63\n    if form==11:return g<.14\n    if form==12:return p>.70\n    if form==13:return g<.10 and c<.18\n    if form==14:return p>.78 and g<.055')
        if cfg.get('closer'):
            assert not set(cfg.get('opener',{})).intersection(cfg['closer'])
            self.code('closing29','sunset29','history29')
            self.replace('closing29.py','CLOSE={}','CLOSE='+repr(cfg['closer']))
            for m,(name,*args) in cfg['closer'].items():
                self.trained(name,'close29_'+name+'.npz')
            if cfg.get('opener'):
                self.replace('router27.py','        e.forecast26=Pioneer(e,z,cfg) if cfg else Course(e,z)',
                    '        from closing29 import Closer,CLOSE\n        ending=CLOSE.get(e.surface24)\n        e.forecast26=Pioneer(e,z,cfg) if cfg else Closer(e,z,ending) if ending else Course(e,z)')
            else:
                self.replace('router27.py',"if not hasattr(e,'forecast26'):e.forecast26=Course(e,encode(e.k,o))",
                    "if not hasattr(e,'forecast26'):\n        from closing29 import Closer,CLOSE\n        z=encode(e.k,o)\n        ending=CLOSE.get(e.surface24)\n        e.forecast26=Closer(e,z,ending) if ending else Course(e,z)")
        lines=['    def act(self, obs):']
        if cfg.get('divider'):
            self.code('shelf29','handover29')
            tick,method=cfg['divider']
            self.net('pass8',tick,'quay29_'+str(tick)+'.npz')
            lines+=['        if self.surface24 == 8:','            import handover29',f"            return handover29.run(self, obs, Episode.route29, '{tick}', {method})"]
        for m,spec in cfg.get('routes',{}).items():
            self.code('conductor29')
            for name in {spec[0].replace('@',str(i)).replace('~',str(j))for i in (0,1)for j in range(3)}:self.table(m,name)
            lines+=[f'        if self.surface24 == {m}:','            import conductor29',f'            return conductor29.action(self, obs, Episode.route29, {spec!r})']
        for m,spec in cfg.get('response',{}).items():
            assert m not in cfg.get('routes',{})
            self.code('remote29')
            for name in {spec[0].replace('@',str(i))for i in (0,1)}:self.table(m,name)
            lines+=[f'        if self.surface24 == {m}:','            import remote29',f'            return remote29.go(self, obs, Episode.route29, {spec!r})']
        if len(lines)>1:
            lines+=['        return self.route29(obs)','','    def route29(self, obs):']
            self.replace('submission.py','    def act(self, obs):','\n'.join(lines))
        if cfg.get('stand'):
            self.code('standin29')
            self.replace('submission.py','    def act(self, obs):','    def act(self, obs):\n        import standin29\n        return standin29.apply(self, obs, Episode.default29, '+repr(cfg['stand'])+')\n\n    def default29(self, obs):')
        if cfg.get('meal'):
            self.code('lastmeal29')
            self.replace('submission.py','    def act(self, obs):','    def act(self, obs):\n        mode = '+repr(cfg['meal'])+'.get(self.surface24)\n        if mode is not None and obs["step"] >= 315 and not self.k.bridge:\n            import lastmeal29\n            return lastmeal29.respond(self, obs, Episode.normal29, mode)\n        return self.normal29(obs)\n\n    def normal29(self, obs):')
        if cfg.get('sunrise'):
            self.code('sunrise29','onward29','history29','arrange29')
            self.replace('sunrise29.py','STARTS={}','STARTS='+repr(cfg['sunrise']))
            for key,gate,limit in cfg['sunrise'].values():
                self.trained(key,'sunrise29_'+key+'.npz')
            self.replace('submission.py','    def act(self, obs):','    def act(self, obs):\n        import sunrise29\n        return sunrise29.act(self, obs, Episode.original45)\n\n    def original45(self, obs):')
    def validate(self):
        assert len(self.files)<=2000 and 'submission.py'in self.files
        assert sum(map(len,self.files.values()))<512*(1<<20)
        for k,raw in self.files.items():
            assert Path(k).name==k and '\\'not in k and k.endswith(('.py','.npz')),k
            if k.endswith('.py'):compile(raw,k,'exec')
            elif self.before.get(k)!=inbytes(raw):
                with np.load(io.BytesIO(raw),allow_pickle=False)as g:
                    for key in g.files:assert np.isfinite(g[key]).all(),(k,key)
    def store(self):
        root=WORK/'variants'/self.tag
        root.mkdir(exist_ok=True,parents=True)
        path=root/'oj.zip'
        src=root/'src';src.mkdir(exist_ok=True)
        digest={k:inbytes(x)for k,x in self.files.items()}
        if path.exists():
            assert read(root/'package.json')['files']==digest,'Existing tag refers to different bytes'
        else:
            with zipfile.ZipFile(path,'x')as archive:
                for k,raw in sorted(self.files.items()):
                    dest=src/k
                    if dest.exists():assert sha(dest)==digest[k]
                    else:dest.write_bytes(raw)
                    info=zipfile.ZipInfo(k,(2026,12,29,0,0,0))
                    info.create_system=0
                    info.external_attr=0o100644<<16
                    archive.writestr(info,raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
            desc=dict(tag=self.tag,anchor=GALE,archive=sha(path),size=path.stat().st_size,unpacked=sum(map(len,self.files.values())),count=len(self.files),
                  config=self.options,training=self.training,files=digest,sources=self.origin,build=memo([Path(__file__),BUILD/'recipes29.py',BUILD/'common29.py']))
            save(root/'package.json',desc)
        meta=read(root/'package.json')
        assert sha(path)==meta['archive'] and path.stat().st_size<512*(1<<20)
        with zipfile.ZipFile(path)as z:
            assert len(z.namelist())==meta['count']and z.testzip()is None
            assert {k:inbytes(z.read(k))for k in z.namelist()}==digest=={p.name:sha(p)for p in src.iterdir()}
        print(self.tag,meta['count'],meta['size'],meta['unpacked'],meta['archive'],flush=True)
        print('changes',*[k for k in sorted(digest)if self.before.get(k)!=digest[k]],flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        budget(3000)
        bundle=Bundle(tag,RECIPES[tag])
        bundle.apply();bundle.validate();bundle.store()
        del bundle

