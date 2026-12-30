"""Assemble and verify particular optional controllers. No development harness is deployed."""
from setup30 import *
import io
def net30(bundle,tag,step,name):
    directory=HOME/'nets'/tag
    if not directory.is_dir():return False
    path=directory/('net'+str(step)+'.npz')
    state=read(directory/'current.json')
    assert state['checkpoints'][str(step)]==sha(path)
    bundle.put(name,path)
    return True
def apply(bundle):
    opts=bundle.options
    if opts.get('sail'):
        from makesail30 import patch
        patch(bundle.files,opts['sail'])
        bundle.put('sail30.py',P/'sail30.py')
    if opts.get('beacon'):
        assert opts['joint']
        bundle.put('beacon30.py',P/'beacon30.py')
        bundle.replace('journey29.py','import joint29','import joint29\nimport beacon30')
        bundle.replace('journey29.py','fn=joint29.values','fn=beacon30.values if len(x)==1344 else joint29.values')
        bundle.replace('journey29.py','        self.actor=cls(e.k,z,e.role)','        if self.name in '+repr(tuple(opts['beacon']))+':cls=beacon30.Beacon\n        self.actor=cls(e.k,z,e.role)')
    if opts.get('oars'):
        bundle.put('oar30.py',P/'oar30.py')
        for m in opts['oars']:
            n=f'oar30_{m}.npz'
            bundle.put(n,P/n)
        bundle.replace('launch29.py','        self.probe=ctor(e.k,z,e.role,self.m)',
            '        if self.m in '+repr(tuple(opts['oars']))+':\n            import oar30\n            ctor=oar30.House if self.m==9 else oar30.Hall\n        self.probe=ctor(e.k,z,e.role,self.m)')
    if opts.get('twin'):
        name,t,limit,remain=opts['twin']
        pack=HOME/'twins'/name/'s1.npz'
        assert sha(pack)==read(pack.with_suffix('.json'))['archive']
        small=io.BytesIO()
        with np.load(pack,allow_pickle=False)as data:
            np.savez_compressed(small,**{k:data[k]for k in ('states','dims','ticks','actions')})
        target=P/f'duo30_{name}_1.npz'
        if not target.exists():target.write_bytes(small.getvalue())
        assert target.read_bytes()==small.getvalue()
        bundle.put(target.name,target)
        bundle.put('twin30.py',P/'twin30.py')
        bundle.replace('submission.py','    def act(self, obs):',f'''    def act(self, obs):
        if self.surface24==3 and obs["players"][self.role]["position"][0]>self.k.w//2:
            import twin30
            return twin30.play(self,obs,Episode.regular30,({name!r},),{t},{limit},3,{remain})
        return self.regular30(obs)

    def regular30(self, obs):''')
    if opts.get('festival'):
        bundle.put('festival30.py',P/'festival30.py')
        bundle.replace('submission.py','    def act(self, obs):',f'''    def act(self, obs):
        if self.surface24 is None and not self.k.bridge:
            import festival30
            return festival30.act(self,obs,Episode.standard30,{opts['festival']!r})
        return self.standard30(obs)

    def standard30(self, obs):''')

