"""Build the frozen V14 inference archive from the V13 release and saved training weights."""
from lab14 import *
from dynamics import initial
import subprocess,io
S=R/'src'
CHOICES={1:(12,'chef1-1600','stress1-1750'),4:(12,'chef4-1600','stress4-1750'),
         5:(13,'chef5-1600','stress5-1750'),6:(10,'deep6-4200','stress6-2100'),
         7:(16,None,'stress7-2100'),9:(16,None,'stress9-2100')}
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
    for n in ['line14.py','chef14.py','switch14.py','replan14.py']:
        x=(D/n).read_text(encoding='utf-8-sig')
        if n=='switch14.py':
            x=x[:x.index('    if m>=40:')]+x[x.index('    weak='):]
            x=x[:x.index('    if m in (0,')]+x[x.index('    if 10<=m<=19:'):]
            x=x.replace('    if 10<=m<=19:', '    if m in (10,12,13,16):').replace('        if m==19:weight=0 if weak else .8\n','')
        (S/n).write_bytes(x.encode())
        names.add(n)
    arrays={};digests={}
    for i,(m,a,b) in CHOICES.items():
        arrays[f'board{i}']=np.array(initial(public()[i],1)['objects'],dtype=np.int8)
        arrays[f'mode{i}']=np.asarray(m,dtype=np.int32)
        for letter,key in [('A',a),('B',b)]:
            if not key:continue
            file=D/'train'/(key+'.raw')
            flat=np.fromfile(file,'<f4')
            assert flat.shape==(13960,) and np.isfinite(flat).all()
            arrays[letter+str(i)]=flat
            digests[key]=sha(file)
    buf=io.BytesIO()
    np.savez(buf,**arrays)
    (S/'actors14.npz').write_bytes(buf.getvalue())
    names.add('actors14.npz')
    sub=patch((S/'submission.py').read_text(encoding='utf8'),'from dispatch13 import Team,attempt','from dispatch13 import attempt\nfrom line14 import Team,load14\nfrom switch14 import hybrid')
    sub=patch(sub,'        root = Path(artifact_dir)','        root = Path(artifact_dir)\n        self.routes14 = load14(root / "actors14.npz")')
    sub=patch(sub,'        self.k = kitchen(obs)','        self.k = kitchen(obs)\n        self.models14 = agent.routes14.get(tuple(map(tuple,obs["objects"])))')
    sub=patch(sub,'    def act(self, obs):\n        k = self.k','''    def act(self, obs):
        if not self.active and self.models14 is not None:
            mode,nets=self.models14
            return hybrid(self,obs,mode,nets,Episode.v13act)
        return self.v13act(obs)

    def v13act(self, obs):
        k = self.k''')
    (S/'submission.py').write_bytes(sub.encode())
    (S/'manifest.txt').write_bytes(('\n'.join(sorted(names))+'\n').encode())
    proc=subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],capture_output=True,text=True,check=True)
    (R/'logs/manifest.txt').write_bytes(proc.stdout.encode())
    sig=freeze(S)
    save(R/'logs/integration.json',dict(archive=sig,base=old,script=sha(Path(__file__)),files={n:sha(S/n)for n in sorted(names)},choices=CHOICES,weights=digests))
    print(sig,len(names),(R/'oj.zip').stat().st_size)
