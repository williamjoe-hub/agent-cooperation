"""Rebuild a deterministic inference archive using the frozen V10 release."""
from lab11 import *
import shutil,subprocess
S=R/'src'
def patch(t,x,y):
    assert t.count(x)==1,x
    return t.replace(x,y)
if __name__=='__main__':
    old=freeze(R/'base')
    assert old==read(D/'design.json')['base']
    with zipfile.ZipFile(R/'base/oj.zip') as z:
        names=set(z.namelist())
        for n in names:
            assert Path(n).name==n
            (S/n).write_bytes(z.read(n))
    for loc in ('rooms11/loading11.py','ring11/selected11.py','joint11/joint11.py','forecast11.py','dispatch11.py','match11.py'):
        n=Path(loc).name
        if n=='selected11.py':n='ring9.py'
        data=(D/loc).read_bytes().decode('utf-8-sig')
        if n=='forecast11.py':
            data=patch(data,'from route11 import anticipate','from service8 import anticipate')
        (S/n).write_bytes(data.encode('utf-8'))
        names.add(n)
    sub=patch((S/'submission.py').read_text(encoding='utf8'),'from transpose10 import Team','from joint11 import Team')
    (S/'submission.py').write_bytes(sub.encode())
    a=patch((S/'responder.py').read_text(encoding='utf8'),'import reconnect','import reconnect\nimport dispatch11')
    a=patch(a,'    def policy(self, z, remaining):','''    def policy(self, z, remaining):
        return dispatch11.respond(self, z, remaining, Responder.previous_policy)

    def previous_policy(self, z, remaining):''')
    (S/'responder.py').write_bytes(a.encode())
    (S/'manifest.txt').write_bytes(('\n'.join(sorted(names))+'\n').encode())
    proc=subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],capture_output=True,text=True,check=True)
    (R/'logs/manifest.txt').write_bytes(proc.stdout.encode())
    sig=freeze(S)
    save(R/'logs/integration.json',dict(archive=sig,base=old,script=sha(Path(__file__)),files={n:sha(S/n)for n in sorted(names)}))
    print(sig,len(names),(R/'oj.zip').stat().st_size)

