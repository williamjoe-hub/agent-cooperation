"""Construct a deterministic V13 submission from the verified V12 release."""
from lab13 import *
import subprocess
S=R/'src'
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
    for n in ['dispatch13.py','work13.py','work_rescue.py','work_self.py','work_invite.py','work_tunnel.py','work_claim.py','work_last.py']:
        data=(D/n).read_text(encoding='utf-8-sig')
        if n=='work13.py':
            data=data.split('def decide(')[0]
        if n=='work_invite.py':
            data=data.replace('if r.door if hasattr(r,\'door\') else False:',"if getattr(r,'door',None) is not None:")
        (S/n).write_bytes(data.encode())
        names.add(n)
    sub=patch((S/'submission.py').read_text(encoding='utf8'),'from joint11 import Team','from dispatch13 import Team,attempt')
    sub=patch(sub,'    def act(self, obs):\n        k = self.k','''    def act(self, obs):
        k = self.k
        if not self.active:
            move = attempt(self,encode(k,obs),obs["remaining"])
            if move is not None:
                return move''')
    (S/'submission.py').write_bytes(sub.encode())
    (S/'manifest.txt').write_bytes(('\n'.join(sorted(names))+'\n').encode())
    proc=subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],capture_output=True,text=True,check=True)
    (R/'logs/manifest.txt').write_bytes(proc.stdout.encode())
    sig=freeze(S)
    save(R/'logs/integration.json',dict(archive=sig,base=old,script=sha(Path(__file__)),files={n:sha(S/n)for n in sorted(names)}))
    print(sig,len(names),(R/'oj.zip').stat().st_size)
