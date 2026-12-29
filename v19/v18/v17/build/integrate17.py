"""Rebuild the inference-only archive from verified V16 files and selected checkpoints."""
from lab17 import *
import io,subprocess
from dynamics import initial
DEST=R
S=DEST/'src'
CHOICES={
    1:(39,),
    4:(41,'belief4-1800','dual4-2700'),
    5:(3,'belief5-2400','dual5-2700'),
    7:(1,'belief7-2400'),
    8:(60,'demand8-2050','train8-2050'),
    9:(42,'belief9-2400','dual9-2700')}
REGIONS={-1:(60,'demandhandoff-2050','trainhandoff-2050')}
for j,fam in enumerate(('ring','bottleneck','multiroom'),1):
    REGIONS[j]=(4,'wild'+fam+'-700','wild'+fam+'-2800')

def patch(s,x,y):
    assert s.count(x)==1,x
    return s.replace(x,y)
if __name__=='__main__':
    old=freeze(R/'base')
    assert old==read(D/'design.json')['base']
    with zipfile.ZipFile(R/'base/oj.zip')as z:
        names=set(z.namelist())
        for n in names:
            assert Path(n).name==n
            (S/n).write_bytes(z.read(n))
    for n in ['play17.py','shelves17.py','lane17.py','relief17.py','stock17.py']:
        (S/n).write_bytes((D/n).read_bytes())
        names.add(n)
    arrays={};digests={}
    for typ,configs in [('board',CHOICES),('zone',REGIONS)]:
        for i,(m,*models) in configs.items():
            tag=typ+str(i)
            arrays['key'+tag]=np.asarray(initial(public()[i],1)['objects'] if typ=='board' else i,dtype=np.int8)
            arrays['mode'+tag]=np.asarray(m,dtype=np.int32)
            for num,label in enumerate(models):
                path=D/'train'/(label+'.raw')
                x=np.fromfile(path,'<f4')
                assert x.size==(18072 if m==60 else 21128) and np.isfinite(x).all()
                arrays[f'net{tag}_{num}']=x
                digests[label]=sha(path)
    buf=io.BytesIO()
    np.savez(buf,**arrays)
    (S/'actors17.npz').write_bytes(buf.getvalue())
    names.add('actors17.npz')
    sub=patch((S/'submission.py').read_text(encoding='utf8'),'import switch16','import switch16\nimport play17')
    sub=patch(sub,'        root = Path(artifact_dir)','        root = Path(artifact_dir)\n        self.table17 = play17.load(root / "actors17.npz")')
    sub=patch(sub,'        self.config16 = switch16.select(self,obs,agent.table16)','        self.config16 = switch16.select(self,obs,agent.table16)\n        self.config17 = play17.select(self,obs,agent.table17)')
    sub=patch(sub,'    def act(self, obs):','''    def act(self, obs):
        if not self.active and self.config17 is not None:
            return play17.choose(self,obs,Episode.v16act)
        return self.v16act(obs)

    def v16act(self, obs):''')
    (S/'submission.py').write_bytes(sub.encode())
    (S/'manifest.txt').write_bytes(('\n'.join(sorted(names))+'\n').encode())
    proc=subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],capture_output=True,text=True,check=True)
    (DEST/'logs/manifest.txt').write_bytes(proc.stdout.encode())
    sig=freeze(S)
    save(DEST/'logs/integration.json',dict(archive=sig,base=old,script=sha(Path(__file__)),files={n:sha(S/n)for n in sorted(names)},choices=CHOICES,regions=REGIONS,weights=digests))
    print(sig,len(names),(DEST/'oj.zip').stat().st_size)
