"""Build the V15 policy deterministically from frozen actors and the V14 release."""
from lab15 import *
from dynamics import initial
import subprocess,io
S=R/'src'
CHOICES={1:20,4:20,6:11,7:20,9:20}
REGIONS={2:(33,'bottleneck'),3:(31,'multiroom')}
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
    for n in ['branch15.py','release15.py','serve15.py','chef15.py']:
        (S/n).write_bytes((D/n).read_text(encoding='utf-8-sig').encode())
        names.add(n)
    arrays={};digests={}
    def weight(label,key):
        f=D/'train'/(key+'.raw')
        x=np.fromfile(f,'<f4')
        assert x.shape==(17032,) and np.isfinite(x).all()
        arrays[label]=x
        digests[key]=sha(f)
    for i,m in CHOICES.items():
        arrays[f'board{i}']=np.asarray(initial(public()[i],1)['objects'],dtype=np.int8)
        arrays[f'mode{i}']=np.asarray(m,dtype=np.int32)
        weight(f'actor{i}',f'aid{i}-2400')
    for zone,(code,tag) in REGIONS.items():
        arrays[f'task{zone}']=np.asarray(code,dtype=np.int32)
        weight(f'region{zone}',f'atlas{tag}-3900')
    buf=io.BytesIO()
    np.savez(buf,**arrays)
    (S/'actors15.npz').write_bytes(buf.getvalue())
    names.add('actors15.npz')
    sub=patch((S/'submission.py').read_text(encoding='utf8'),'from line14 import Team,load14','from line14 import load14\nfrom branch15 import Team\nimport serve15')
    sub=patch(sub,'        root = Path(artifact_dir)','        root = Path(artifact_dir)\n        self.table15 = serve15.load(root / "actors15.npz")')
    sub=patch(sub,'        self.response.unseen = not entries','        self.response.unseen = not entries\n        self.opt15 = serve15.select(self,obs,agent.table15)')
    sub=patch(sub,'    def act(self, obs):\n        if not self.active and self.models14','''    def act(self, obs):
        if not self.active and self.opt15 is not None:
            return serve15.follow(self,obs,Episode.v14act)
        return self.v14act(obs)

    def v14act(self, obs):
        if not self.active and self.models14''')
    (S/'submission.py').write_bytes(sub.encode())
    (S/'manifest.txt').write_bytes(('\n'.join(sorted(names))+'\n').encode())
    proc=subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],capture_output=True,text=True,check=True)
    (R/'logs/manifest.txt').write_bytes(proc.stdout.encode())
    sig=freeze(S)
    save(R/'logs/integration.json',dict(archive=sig,base=old,script=sha(Path(__file__)),files={n:sha(S/n)for n in sorted(names)},choices=CHOICES,regions=REGIONS,weights=digests))
    print(sig,len(names),(R/'oj.zip').stat().st_size)

