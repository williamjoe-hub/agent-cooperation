"""Rebuild the inference-only archive from verified V17 accelerated files and selected checkpoints."""
from lab18 import *
import io,subprocess
from dynamics import initial
DEST=R
S=DEST/'src'
CHOICES={1:(16,'league1-4000'),4:(5,'league4-4000'),
         9:(61,'spatial9-3600','league9-4000')}
REGIONS={1:(5,'layoutring-4500'),3:(5,'layoutmultiroom-4500')}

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
    for n in ['play18.py','compose18.py','tasks18.py']:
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
                assert x.size==19096 and np.isfinite(x).all()
                arrays[f'net{tag}_{num}']=x
                digests[label]=sha(path)
    buf=io.BytesIO()
    np.savez(buf,**arrays)
    (S/'actors18.npz').write_bytes(buf.getvalue())
    names.add('actors18.npz')
    sub=patch((S/'submission.py').read_text(encoding='utf8'),'import play17','import play17\nimport play18')
    sub=patch(sub,'        root = Path(artifact_dir)','        root = Path(artifact_dir)\n        self.table18 = play18.load(root / "actors18.npz")')
    sub=patch(sub,'        self.config17 = play17.select(self,obs,agent.table17)','        self.config17 = play17.select(self,obs,agent.table17)\n        self.config18 = play18.select(self,obs,agent.table18)')
    sub=patch(sub,'    def act(self, obs):','''    def act(self, obs):
        if not self.active and self.config18 is not None:
            return play18.choose(self,obs,Episode.v17act)
        return self.v17act(obs)

    def v17act(self, obs):''')
    sub=patch(sub,'from branch15 import Team','from compose18 import Team')
    (S/'submission.py').write_bytes(sub.encode())
    (S/'manifest.txt').write_bytes(('\n'.join(sorted(names))+'\n').encode())
    proc=subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],capture_output=True,text=True,check=True)
    (DEST/'logs/manifest.txt').write_bytes(proc.stdout.encode())
    sig=freeze(S)
    save(DEST/'logs/integration.json',dict(archive=sig,base=old,script=sha(Path(__file__)),files={n:sha(S/n)for n in sorted(names)},choices=CHOICES,regions=REGIONS,weights=digests))
    print(sig,len(names),(DEST/'oj.zip').stat().st_size)

