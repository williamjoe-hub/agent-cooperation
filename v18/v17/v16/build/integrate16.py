"""Build a portable V16 inference bundle. Only keep models selected on development data."""
from lab16 import *
import io,subprocess
from dynamics import initial
S=R/'src'
REGIONS={0:('open',1225),2:('bottleneck',1225)}
CHOICES={
 1:(24,'remember1-3650','broaden1-3600'),
 2:(33,None,None),
 4:(25,'remember4-1824','broaden4-1800'),
 7:(23,'remember7-3650',None),
 9:(25,'remember9-1824','broaden9-1800')
}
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
    for n in ['memory16.py','switch16.py','filter16.py','hatch16.py','request16.py']:
        s=(D/n).read_text(encoding='utf-8-sig')
        if n=='memory16.py':
            s=s.replace('from event16 import Record','from switch14 import Match as Record')
            s=s.replace('self.rates=[0.]*10','self.clash=0\n        self.rates=[0.]*10')
            s=s.replace('        q,u=old','        self.clash=self.clash+1 if k.moves[old[i]][self.last]!=z[i] else 0\n        q,u=old')
            s=s[:s.index('    if w.shape==')]+s[s.index('    assert w.shape=='):]
            s=s[:s.index('    if m==20:')]+'''    if m in (23,24,25):
'''+s[s.index('        from chef14'):]
            s=s.replace('23:.55,24:.72,25:.35,26:.5,27:.65,28:.4,29:.4','23:.55,24:.72,25:.35').replace('24,25,28,29','24,25')
        (S/n).write_bytes(s.encode())
        names.add(n)
    arrays={};digests={}
    for i,(m,l,r) in CHOICES.items():
        arrays[f'board{i}']=np.asarray(initial(public()[i],1)['objects'],dtype=np.int8)
        arrays[f'code{i}']=np.asarray(m,dtype=np.int32)
        for part,id in [('left',l),('right',r)]:
            if not id:continue
            path=D/'train'/(id+'.raw')
            x=np.fromfile(path,'<f4')
            assert x.size==21128 and np.isfinite(x).all()
            arrays[part+str(i)]=x
            digests[id]=sha(path)
    for zone,(family,iteration) in REGIONS.items():
        arrays['area'+str(zone)]=np.asarray(zone,dtype=np.int32)
        for head in ('route','crossroute'):
            label=f'{head}{family}-{iteration}'
            file=D/'train'/(label+'.raw')
            x=np.fromfile(file,'<f4')
            assert x.shape==(21128,) and np.isfinite(x).all()
            arrays[head+str(zone)]=x
            digests[label]=sha(file)
    buf=io.BytesIO()
    np.savez(buf,**arrays)
    (S/'actors16.npz').write_bytes(buf.getvalue())
    names.add('actors16.npz')
    sub=patch((S/'submission.py').read_text(encoding='utf8'),'import serve15','import serve15\nimport switch16')
    sub=patch(sub,'        root = Path(artifact_dir)','        root = Path(artifact_dir)\n        self.table16 = switch16.load(root / "actors16.npz")')
    sub=patch(sub,'        self.response.unseen = not entries','        self.response.unseen = not entries\n        self.config16 = switch16.select(self,obs,agent.table16)')
    sub=patch(sub,'    def act(self, obs):\n        if not self.active and self.opt15','''    def act(self, obs):
        if not self.active and self.config16 is not None:
            return switch16.choose(self,obs,Episode.v15act)
        return self.v15act(obs)

    def v15act(self, obs):
        if not self.active and self.opt15''')
    (S/'submission.py').write_bytes(sub.encode())
    (S/'manifest.txt').write_bytes(('\n'.join(sorted(names))+'\n').encode())
    proc=subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],capture_output=True,text=True,check=True)
    (R/'logs/manifest.txt').write_bytes(proc.stdout.encode())
    sig=freeze(S)
    save(R/'logs/integration.json',dict(archive=sig,base=old,script=sha(Path(__file__)),files={n:sha(S/n)for n in sorted(names)},choices=CHOICES,regions=REGIONS,weights=digests))
    print(sig,len(names),(R/'oj.zip').stat().st_size)

