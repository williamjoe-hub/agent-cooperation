"""Assemble on top of V22-S. Only inference modules and learned parameters go to oj.zip."""
from lab23 import *
from dynamics import initial
import shutil,subprocess
S=R/'src'
def build():
    base=freeze(R/'base')
    assert base==read(D/'design.json')['base']
    with zipfile.ZipFile(R/'base/oj.zip')as z:
        install=set(z.namelist())
        assert all(n==Path(n).name for n in install)
        z.extractall(S)
    for p,name in [(D/'response23.py','response23'),(D/'signals23.py','signals23'),(R/'relay/careful23.py','relay23'),
                   (R/'room/room23_safe.py','room23'),(R/'pg/guard23.py','pg23')]:
        target=name+'.py';shutil.copyfile(p,S/target);install.add(target)
    groups={0:['macro'],1:['macro','motion','long'],4:['macro','motion'],6:['macro','motion','long'],9:['macro','motion']}
    with np.load(D/'model.npz',allow_pickle=False)as f:w={f'w{n}':v for n,v in enumerate(f.values())}
    count={}
    for m,tags in groups.items():
        w['map'+str(m)]=np.asarray(initial(public()[m],1)['objects'],'i1')
        with np.load(D/f'train/witness{m}.npz',allow_pickle=False)as f:
            w['seen'+str(m)]=f['keys'];w['freq'+str(m)]=f['prob']
        for n in tags:
            folder=D if n=='long'else P22/'build'
            g=dict(long=0,macro=1,motion=3)[n]
            p=folder/'train'/f'{n}{m}_{g}.data'
            assert sha(p)==read(p.with_suffix('.json'))['data']
            a=np.fromfile(p,'u8,u4,u4')
            t=f'{m}_{n}'
            assert np.all(a['f0'][1:]>a['f0'][:-1]) and max(a['f1'])<=5
            w['k'+t]=np.ascontiguousarray(a['f0']);w['a'+t]=a['f1'].astype('u1')
            count[t]=len(a)
    np.savez(S/'response23.npz',**w);install.add('response23.npz')
    p=S/'submission.py';s=p.read_text(encoding='utf8')
    s=s.replace('from pair22 import Team','from pair22 import Team\nimport response23, room23, relay23, pg23')
    s=s.replace('        root = Path(artifact_dir)','''        root = Path(artifact_dir)
        self.table23 = response23.load(root / "response23.npz")''')
    s=s.replace('        self.k = kitchen(obs)','''        self.k = kitchen(obs)
        self.config23 = agent.table23.get(tuple(map(tuple,obs["objects"])))''')
    s=s.replace('    def act(self, obs):','''    def act(self, obs):
        if not self.active:
            if self.config23 is not None:
                return response23.choose(self,obs,Episode.local23,self.config23)
            if self.response.unseen:
                if self.k.bridge:
                    return relay23.choose(self,obs,Episode.v22act)
                return room23.choose(self,obs,Episode.v22act)
        return self.v22act(obs)

    def local23(self, obs):
        if self.config23[0]==9:
            prob=self.det23.score23
            if getattr(self,'tick23',0)>0 or (prob is not None and prob[3]>.25):
                return pg23.choose(self,obs,Episode.v22act)
        return self.v22act(obs)

    def v22act(self, obs):''')
    p.write_bytes(s.encode())
    (S/'manifest.txt').write_bytes(('\n'.join(sorted(install))+'\n').encode())
    subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],stdout=subprocess.DEVNULL,check=True)
    sig=freeze(S)
    with zipfile.ZipFile(R/'oj.zip')as f:
        assert set(f.namelist())==install and f.testzip()is None
        raw=sum(info.file_size for info in f.infolist())
    meta=dict(base=base,archive=sig,files=len(install),compressed=(R/'oj.zip').stat().st_size,expanded=raw,entries=sum(count.values()))
    print(meta,flush=True)
    save(R/'logs/integration.json',dict(meta,tables=count,hashes={n:sha(S/n)for n in sorted(install)},script=sha(Path(__file__))))
if __name__=='__main__':build()

