"""Build the selected controller from the frozen V8-R release."""
from lab9 import *
import shutil,subprocess
S=R/'src'
def replace(t,a,b):
    assert t.count(a)==1,a
    return t.replace(a,b)
def main():
    base=R/'base'
    assert freeze(base)==read(D/'design.json')['base']
    with zipfile.ZipFile(base/'oj.zip') as z:
        files=set(z.namelist())
        for n in files:
            assert Path(n).name==n
            (S/n).write_bytes(z.read(n))
    chosen=['lane9/universal9.py','motion9/serve9.py','pair9/ring9.py','closing9.py','open9.py']
    for item in chosen:
        n=Path(item).name
        files.add(n)
        shutil.copyfile(D/item,S/n)
    t=(S/'submission.py').read_text(encoding='utf8')
    t=replace(t,'import relay_handoff','import relay_handoff\nimport universal9\nimport closing9')
    t=replace(t,'            supply = relay_handoff.response(self, z, obs["remaining"])','''            supply = universal9.response(self, z, obs["remaining"])
            if supply is None:
                supply = relay_handoff.response(self, z, obs["remaining"])''')
    t=replace(t,'            return self.response.policy(z, obs["remaining"])','''            action = self.response.policy(z, obs["remaining"])
            if obs["remaining"] <= 23 and not (self.response.unseen and self.k.ring):
                last = closing9.finish(self.k, z, i, obs["remaining"], 1)
                if last is not None and last != action:
                    self.response.reset_motion()
                    return last
            return action''')
    (S/'submission.py').write_bytes(t.encode())
    t=(S/'responder.py').read_text(encoding='utf8')
    t=replace(t,'import service8','import service8\nimport ring9\nimport serve9\nimport open9')
    t=replace(t,'    def policy(self, z, remaining):','''    def policy(self, z, remaining):
        via = ring9.recommend(self, z, remaining)
        if via is not None:
            return via''')
    t=replace(t,'        if self.service_model is not None:\n            action = service8.propose(self, z, remaining)','''        if self.service_model is not None or self.unseen:
            action = (service8.propose(self, z, remaining) if self.service_model is not None
                      else open9.adapt(self, z, remaining))''')
    t=replace(t,'        self.last = a\n        return a','''        a = alt.last = serve9.limited(self, z, remaining, a)
        self.last = a
        return a''')
    (S/'responder.py').write_bytes(t.encode())
    (S/'manifest.txt').write_bytes(('\n'.join(sorted(files))+'\n').encode())
    proc=subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],capture_output=True,text=True,check=True)
    (R/'logs/manifest.txt').write_bytes(proc.stdout.encode())
    sig=freeze(S)
    save(R/'logs/integration.json',dict(archive=sig,base=freeze(base),selected=chosen,files={p:sha(S/p) for p in sorted(files)}))
    print(sig,len(files),(R/'oj.zip').stat().st_size)
if __name__=='__main__':main()
