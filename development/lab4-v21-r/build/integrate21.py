"""Assemble frozen V21. All learned lookup tables refer to visible board states."""
from lab21 import *
from dynamics import initial
import io,subprocess
S=R/'src'
BOARDS={1:[1,3],4:[1,3],5:[1,3],7:[0,1,3],9:[1]}
def patch(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def weights():
    out={};sources={}
    coeff=read(P20/'build/belief.json')
    for m,groups in BOARDS.items():
        key=str(m)
        out['board'+key]=np.asarray(initial(public()[m],1)['objects'],dtype=np.int8)
        out['coef'+key]=np.array(coeff[key])
        fp=D/f'train/witness{m}.npz'
        with np.load(fp,allow_pickle=False) as f:
            out['keys'+key]=f['keys']
            out['prob'+key]=f['prob']
        sources[fp.name]=sha(fp)
        for g in groups:
            tag=f'{m}_{g}'
            path=D/f'train/cycle{tag}.data'
            assert read(path.with_suffix('.json'))['data']==sha(path)
            x=np.fromfile(path,dtype='u8,u4,u4')
            assert np.all(x['f0'][1:]>x['f0'][:-1])and np.max(x['f1'])<6
            out['k'+tag]=np.ascontiguousarray(x['f0'])
            out['u'+tag]=x['f1'].astype('u1')
            sources[path.name]=sha(path)
    buf=io.BytesIO();np.savez(buf,**out);(S/'orbits21.npz').write_bytes(buf.getvalue())
    return sources
def main():
    old=freeze(R/'base')
    assert old==read(D/'design.json')['base']
    S.mkdir(exist_ok=True)
    with zipfile.ZipFile(R/'base/oj.zip')as z:
        names=set(z.namelist())
        for n in names:
            assert Path(n).name==n
            (S/n).write_bytes(z.read(n))
    for folder,name in [('build','canteen21'),('team','team21'),('shift','shift21'),('pass','pass21')]:
        n=name+'.py'
        (S/n).write_bytes((R/folder/n).read_bytes());names.add(n)
    form=weights();names.add('orbits21.npz')
    s=patch((S/'submission.py').read_text(encoding='utf8'),'from route20 import Team','from team21 import Team\nimport canteen21, shift21, pass21')
    s=patch(s,'        root = Path(artifact_dir)','        root = Path(artifact_dir)\n        self.table21 = canteen21.load(root / "orbits21.npz")')
    s=patch(s,'        self.config20 = agent.table20.get(tuple(map(tuple, obs["objects"])))','        self.config20 = agent.table20.get(tuple(map(tuple, obs["objects"])))\n        self.config21 = agent.table21.get(tuple(map(tuple, obs["objects"])))')
    s=patch(s,'    def act(self, obs):','''    def act(self, obs):
        if not self.active:
            if self.k.bridge and self.k.feed:
                return pass21.choose(self,obs,Episode.v20act)
            if self.response.unseen:
                return shift21.choose(self,obs,Episode.v20act)
            if self.config21 is not None:
                return canteen21.choose(self,obs,Episode.v20act,self.config21)
        return self.v20act(obs)

    def v20act(self, obs):''')
    (S/'submission.py').write_bytes(s.encode())
    (S/'manifest.txt').write_bytes(('\n'.join(sorted(names))+'\n').encode())
    proc=subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],capture_output=True,text=True)
    assert not proc.returncode,proc.stderr
    (R/'logs/manifest.txt').write_bytes(proc.stdout.encode())
    sig=freeze(S)
    save(R/'logs/integration.json',dict(archive=sig,base=old,script=sha(Path(__file__)),files={n:sha(S/n)for n in sorted(names)},choices=BOARDS,weights=form))
    print(sig,len(names),(R/'oj.zip').stat().st_size)
if __name__=='__main__':main()
