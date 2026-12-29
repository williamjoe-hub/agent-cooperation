"""Reconstruct the serving/timing alternatives and the frozen V8 agent on V7-S."""
from lab8 import *
import shutil,subprocess,textwrap
S=R/'src'
def readcode(p):return p.read_text(encoding='utf-8-sig')
def install(rel):
    name=rel.split('/')[-1]
    shutil.copyfile(D/rel,S/name)
    return name
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def choose():
    q=read(D/'fourth.json')
    selected=[]
    for entry in q['results']:
        if entry.get('skip'):continue
        data=entry['delta']
        # Require a nonnegative return for every development partner and 0.15 / episode.
        for pos in [2,1]:
            n=entry['n']*2*len(data)
            gains=[v[pos] for v in data.values()]
            if min(gains)>=0 and sum(gains)>.15*n:
                selected.append((entry['idx'],entry['profile'],q['config']['modes'][pos]))
                break
    assert selected==[(7,0,10)]
    check=read(D/'verify.json')
    checknext=next(v for v in check['results'] if v['idx']==selected[0][0])
    assert min(d[1] for d in checknext['delta'].values())>=0
    from dynamics import initial
    out={}
    for i,p,m in selected:
        out['board'+str(i)]=np.array(initial(public()[i],1)['objects'],dtype='i1')
        out['model'+str(i)]=np.array(p,dtype='i1')
    np.savez_compressed(S/'timing8.npz',**out)
    return selected
def module():
    a=readcode(D/'collab8.py')
    a=a[a.index('@lru_cache(65536)'):a.index('def find(')]
    b=readcode(D/'tactic8.py')
    b=b[b.index('class Anticipated'):b.index('def tactic(')]
    out='''"""Estimate the teammate's time to a plate and plan shared service around that job."""
from functools import lru_cache
from core import PROFILES
from dynamics import step
from cross import serve,retreat
from robust import Planner

'''+a+b+'''def propose(actor,z,remaining):
    alt=actor.generic
    if alt.n<12 or min(actor.scores)<.17*max(actor.acc,1):return None
    i=actor.i
    j=1-i
    k=actor.k
    p=getattr(actor,'chosen8',[])
    if not p or (p[-1][0]!=z and (p[-1][0][i]!=z[i] or p[-1][0][2:]!=z[2:] or k.moves[z[i]][p[-1][1]]//4==z[j]//4)):
        p=list(reversed(plan8(k,i,z,actor.service_model,min(remaining,67))))
        actor.chosen8=p
    if p and alt.wait<24:return p.pop()[1]
    return None
'''
    (S/'service8.py').write_text(out,encoding='utf8')
def main():
    assert freeze(R/'base')=='636e2b4291de1396425d5dd9145e827be8df0dabb9489b4b19c1ab8916b11406'
    with zipfile.ZipFile(R/'base/oj.zip') as z:
        files=z.namelist()
        z.extractall(S)
    selected=choose()
    module()
    files+=['service8.py','timing8.npz']
    for rel in ['transfer8/transfer8.py','transfer8/handoff8.py','gener8/passage8.py','gener8/corridor.py','handoff8/relay_handoff.py']:files.append(install(rel))
    src=readcode(S/'submission.py')
    src=replace(src,'from exact import Team','from handoff8 import Team\nimport relay_handoff')
    src=replace(src,'        if entries and obs["step"] == 0:', '''        self.response.unseen = not entries
        self.response.service_model = agent.service.get(tuple(map(tuple,obs["objects"])))
        if entries and obs["step"] == 0:''')
    src=replace(src,'        if not self.active:\n            i = self.role','''        if not self.active:
            supply = relay_handoff.response(self, z, obs["remaining"])
            if supply is not None:
                return supply
            i = self.role''')
    src=replace(src,'        root = Path(artifact_dir)','''        root = Path(artifact_dir)
        with np.load(root / "timing8.npz", allow_pickle=False) as data:
            self.service = {tuple(map(tuple,data[key].tolist())): int(data['model'+key[5:]]) for key in data.files if key.startswith('board')}''')
    (S/'submission.py').write_text(src,encoding='utf8')
    res=readcode(S/'responder.py')
    res=replace(res,'import reconnect','import reconnect\nimport service8\nimport corridor\nimport passage8')
    res=replace(res,'        assign(self, z)','''        if self.service_model is not None:
            action = service8.propose(self, z, remaining)
            if action is not None:
                self.bridge.clear()
                ref.prev = None
                ref.plan.clear()
                alt.plan.clear()
                alt.solo.clear()
                self.last = alt.last = action
                return action
        assign(self, z)''')
    res=replace(res,'            if proposal is None:\n                proposal = narrow_route', '''            if proposal is None and self.unseen:
                proposal = passage8.propose(self, z, remaining)
            if proposal is None:
                proposal = narrow_route''')
    res=replace(res,'        self.last = a\n        return a','''        if self.unseen:
            adjusted = corridor.guard(self, z, a)
            if adjusted != a:
                a = adjusted
                alt.last = a
        self.last = a
        return a''')
    (S/'responder.py').write_text(res,encoding='utf8')
    (S/'manifest.txt').write_text('\n'.join(sorted(files))+'\n',encoding='utf8')
    proc=subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],capture_output=True,text=True,check=True)
    (R/'logs/manifest.txt').write_text(proc.stdout)
    sig=freeze(S)
    save(R/'logs/integration.json',dict(archive=sig,base=freeze(R/'base'),selected=selected,files={p:sha(S/p) for p in sorted(files)}))
    print(sig,len(files),(R/'oj.zip').stat().st_size)
if __name__=='__main__':main()
