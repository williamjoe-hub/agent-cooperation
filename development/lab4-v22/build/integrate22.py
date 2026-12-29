"""Reassemble the submitted controller from the frozen V19 archive and V22 weights."""
from lab22 import *
from dynamics import initial
import shutil,subprocess
S=R/'src'
T=D/'train'
def apply():
    signature=freeze(R/'base')
    assert signature==read(D/'design.json')['base']
    with zipfile.ZipFile(R/'base/oj.zip')as f:
        files=set(f.namelist())
        for name in files:
            assert Path(name).name==name
            (S/name).write_bytes(f.read(name))
    def put(p):
        files.add(p.name)
        shutil.copyfile(p,S/p.name)
    for name in ['belief20','detect20','cross']:
        put(D/(name+'.py'))
    for name in ['terrain','pair','conveyor']:put(R/name/(name+'22.py'))
    put(R/'conveyor/conveyor22.npz')
    shutil.copyfile(D/'final22.py',S/'service22.py')
    files.add('service22.py')
    arrays={}
    stats={}
    for m in (1,4,5,6,7,9):
        arrays[f'map{m}']=np.array(initial(public()[m],1)['objects'],'i1')
        arrays[f'coef{m}']=np.asarray(read(D/'belief.json')[str(m)])
        with np.load(T/f'witness{m}.npz',allow_pickle=False)as w:
            arrays[f'obs{m}']=w['keys'];arrays[f'chance{m}']=w['prob']
        for name,g,valid in [('cool',0,[1,4,5,6,7,9]),('bring',0,[1,4,5,6,7,9]),('macro',1,[1,4,7,9]),('motion',3,[1,4,6])]:
            if m not in valid:continue
            p=T/f'{name}{m}_{g}.data'
            assert read(p.with_suffix('.json'))['data']==sha(p)
            labels=np.fromfile(p,'u8,u4,u4')
            assert np.all(labels['f0'][1:]>labels['f0'][:-1]) and labels['f1'].max()<=5
            key=f'{m}_{name}'
            stats[key]=dict(entries=len(labels),deadline=int(np.count_nonzero(labels['f0']>>57)))
            arrays['k'+key]=np.ascontiguousarray(labels['f0']);arrays['a'+key]=labels['f1'].astype('u1')
    np.savez(S/'service22.npz',**arrays)
    files.add('service22.npz')
    s=(S/'submission.py').read_text(encoding='utf8')
    s=s.replace('from compose19 import Team','from pair22 import Team\nimport service22, terrain22, conveyor22')
    s=s.replace('        root = Path(artifact_dir)','''        root = Path(artifact_dir)
        self.table22 = service22.load(root / "service22.npz")
        self.pass22 = conveyor22.load(root / "conveyor22.npz")''')
    s=s.replace('        self.k = kitchen(obs)','''        self.k = kitchen(obs)
        self.config22 = agent.table22.get(tuple(map(tuple,obs["objects"])))
        self.pass22 = agent.pass22''')
    s=s.replace('    def act(self, obs):','''    def act(self, obs):
        if not self.active:
            if self.config22 is not None:
                return service22.choose(self,obs,Episode.v19act,self.config22)
            if self.response.unseen and not self.k.bridge:
                return terrain22.choose(self,obs,Episode.v19act)
            if not self.response.unseen and conveyor22.eligible(self.k):
                return conveyor22.choose(self,obs,Episode.v19act,self.pass22)
        return self.v19act(obs)

    def v19act(self, obs):''')
    (S/'submission.py').write_text(s,encoding='utf8',newline='\n')
    (S/'manifest.txt').write_text(''.join(x+'\n'for x in sorted(files)),encoding='utf8',newline='\n')
    subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],check=True,stdout=subprocess.DEVNULL)
    digest=freeze(S)
    with zipfile.ZipFile(R/'oj.zip')as f:
        assert set(f.namelist())==files
        raw=sum(x.file_size for x in f.infolist())
    meta=dict(base=signature,archive=digest,files=len(files),expanded=raw,compressed=(R/'oj.zip').stat().st_size,
              rows=sum(x['entries']for x in stats.values()),deadline=sum(x['deadline']for x in stats.values()))
    print(meta,flush=True)
    save(R/'logs/integration.json',dict(meta,stats=stats,script=sha(Path(__file__)),hashes={n:sha(S/n)for n in sorted(files)}))
if __name__=='__main__':apply()


