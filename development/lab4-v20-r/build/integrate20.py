"""Rebuild from the frozen V19 zip and the independently trained response tables."""
from lab20 import *
from dynamics import initial
import io,subprocess
S=R/'src'
BOOKS={1:{2:'dense',3:'action'},4:{1:'smooth'},6:{1:'relay'},7:{2:'dense'},9:{1:'relay',3:'action'}}
def patch(s,x,y):
    assert s.count(x)==1,x
    return s.replace(x,y)
def assemble():
    coeff=read(D/'belief.json');arrays={};digests={}
    for m,choices in BOOKS.items():
        arrays['board'+str(m)]=np.asarray(initial(public()[m],1)['objects'],dtype=np.int8)
        arrays['weights'+str(m)]=np.array(coeff[str(m)])
        if m in (4,9):
            fp=D/'train'/f'posterior{m}.npz'
            with np.load(fp) as f:
                arrays['evidence'+str(m)]=f['keys']
                arrays['forecast'+str(m)]=f['prob']
            digests[fp.name]=sha(fp)
        for g,tag in choices.items():
            name=f'{m}_{g}'
            p=D/'train'/(tag+name+'.data')
            data=np.fromfile(p,dtype=[('k','<u8'),('gap','<f4'),('mass','<f4'),('move','<i4'),('n','<i4')])
            assert sha(p)==read(p.with_suffix('.json'))['data']
            # Retain even rarely visited states, so both roles can continue
            # after a previously unseen lateral movement.
            a,b=np.ascontiguousarray(data['k']),data['move'].astype('u1')
            assert np.all(a[1:]>a[:-1]) and max(b)<6
            arrays['keys'+name]=a;arrays['moves'+name]=b
            digests[p.name]=sha(p)
    buf=io.BytesIO();np.savez(buf,**arrays)
    (S/'actors20.npz').write_bytes(buf.getvalue())
    return digests
if __name__=='__main__':
    old=freeze(R/'base')
    assert old==read(D/'design.json')['base']
    S.mkdir(exist_ok=True)
    with zipfile.ZipFile(R/'base/oj.zip')as z:
        names=set(z.namelist())
        for n in names:
            assert Path(n).name==n
            (S/n).write_bytes(z.read(n))
    for folder,name in [('room','room20'),('solo','route20'),('bridge','bridge20'),('build','play20'),('build','belief20'),('build','detect20')]:
        n=name+'.py'
        (S/n).write_bytes((R/folder/n).read_bytes())
        names.add(n)
    digests=assemble()
    names.add('actors20.npz')
    sub=patch((S/'submission.py').read_text(encoding='utf8'),'import play19','import play19\nimport play20, room20, bridge20')
    sub=patch(sub,'        root = Path(artifact_dir)','        root = Path(artifact_dir)\n        self.table20 = play20.load(root / "actors20.npz")')
    sub=patch(sub,'        self.config19 = play19.select(self,obs,agent.table19)','        self.config19 = play19.select(self,obs,agent.table19)\n        self.config20 = agent.table20.get(tuple(map(tuple, obs["objects"])))')
    sub=patch(sub,'    def act(self, obs):','''    def act(self, obs):
        if not self.active:
            if self.response.unseen:return self.after_room20(obs)
            return room20.choose(self,obs,Episode.after_room20)
        return self.v19act(obs)

    def after_room20(self, obs):
        if self.config20 is not None:
            return play20.move(self,obs,Episode.v19act,self.config20)
        return bridge20.choose(self,obs,Episode.v19act)

    def v19act(self, obs):''')
    sub=patch(sub,'from compose19 import Team','from route20 import Team')
    (S/'submission.py').write_bytes(sub.encode())
    (S/'manifest.txt').write_bytes(('\n'.join(sorted(names))+'\n').encode())
    proc=subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],capture_output=True,text=True,check=True)
    (R/'logs/manifest.txt').write_bytes(proc.stdout.encode())
    sig=freeze(S)
    save(R/'logs/integration.json',dict(archive=sig,base=old,script=sha(Path(__file__)),files={n:sha(S/n)for n in sorted(names)},choices=BOOKS,weights=digests))
    print(sig,len(names),(R/'oj.zip').stat().st_size)

