"""Link compact verified policies to an exact, immutable V18 snapshot."""
from lab19 import *
from dynamics import initial
from combine19 import generate_policy
import io,subprocess
DEST=R/'revised' if '--stage' in sys.argv else R
S=DEST/'src'
BOOKS={1:[1,2],5:[2],6:[1],7:[1],9:[1]}
REGIONS={0:'hallopen-3200',3:'hallmultiroom-3200'}
def patch(s,x,y):
    assert s.count(x)==1,x
    return s.replace(x,y)
if __name__=='__main__':
    old=freeze(R/'base')
    assert old==read(D/'design.json')['base']
    S.mkdir(exist_ok=True)
    with zipfile.ZipFile(R/'base/oj.zip')as z:
        names=set(z.namelist())
        for n in names:
            assert Path(n).name==n
            (S/n).write_bytes(z.read(n))
    generate_policy(S)
    names.add('compose19.py')
    for n in ['play19.py','sign19.py','flow19.py','drive19.py']:
        s=(D/n).read_text()
        if n=='flow19.py':
            s=s[:s.index('def respond')].replace('keys,moves,gaps,mass,num=book','keys,moves=book')
            s=s[:s.index('return int(moves[j])')]+'return int(moves[j])\n'
        (S/n).write_bytes(s.encode())
        names.add(n)
    tables=read(D/'discrim.json');tables['6']=read(D/'side6.json')
    arrays={};digests={}
    def store(tag,label):
        path=D/'train'/(label+'.raw')
        x=np.fromfile(path,'<f4')
        assert x.size==31384 and np.isfinite(x).all()
        arrays['net'+tag]=x
        digests[label]=sha(path)
    for m,groups in BOOKS.items():
        tag=str(m)
        arrays['layout'+tag]=np.asarray(initial(public()[m],1)['objects'],dtype=np.int8)
        if tag in tables:arrays['coef'+tag]=np.array(tables[tag])
        if m==9:store(tag,'guard9-3800')
        for g in groups:
            name=f'{m}_{g}'
            p=D/'train'/('tidysafe'+name+'.data')
            data=np.fromfile(p,dtype=[('k','<u8'),('gap','<f4'),('mass','<f4'),('move','<i4'),('n','<i4')])
            assert sha(p)==read(p.with_suffix('.json'))['data']
            if m==5:data=data[data['n']>=3]
            a,b=np.ascontiguousarray(data['k']),data['move'].astype('u1')
            assert np.all(a[1:]>a[:-1]) and max(b)<6
            arrays['keys'+name]=a;arrays['moves'+name]=b
            digests[p.name]=sha(p)
    for i,label in REGIONS.items():
        key='zone'+str(i)
        arrays['layout'+key]=np.asarray(i,dtype=np.int8)
        store(key,label)
    buf=io.BytesIO()
    np.savez(buf,**arrays)
    (S/'actors19.npz').write_bytes(buf.getvalue())
    names.add('actors19.npz')
    sub=patch((S/'submission.py').read_text(encoding='utf8'),'import play18','import play18\nimport play19')
    sub=patch(sub,'        root = Path(artifact_dir)','        root = Path(artifact_dir)\n        self.table19 = play19.load(root / "actors19.npz")')
    sub=patch(sub,'        self.config18 = play18.select(self,obs,agent.table18)','        self.config18 = play18.select(self,obs,agent.table18)\n        self.config19 = play19.select(self,obs,agent.table19)')
    sub=patch(sub,'    def act(self, obs):','''    def act(self, obs):
        if not self.active and self.config19 is not None:
            return play19.choose(self,obs,Episode.v18act)
        return self.v18act(obs)

    def v18act(self, obs):''')
    sub=patch(sub,'from compose18 import Team','from compose19 import Team')
    (S/'submission.py').write_bytes(sub.encode())
    (S/'manifest.txt').write_bytes(('\n'.join(sorted(names))+'\n').encode())
    proc=subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],capture_output=True,text=True,check=True)
    (DEST/'logs/manifest.txt').write_bytes(proc.stdout.encode())
    sig=freeze(S)
    save(DEST/'logs/integration.json',dict(archive=sig,base=old,script=sha(Path(__file__)),files={n:sha(S/n)for n in sorted(names)},choices=BOOKS,regions=REGIONS,weights=digests))
    print(sig,len(names),(DEST/'oj.zip').stat().st_size)


