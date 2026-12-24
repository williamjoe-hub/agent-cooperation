"""Assemble V12 starting from the frozen V9-R release."""
from lab12 import *
import subprocess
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
    prior=['routes10.py','extra10.npz','decision10.py','transpose10.py','joint11.py','loading11.py','ring9.py']
    new=['layout12/sync12.py','layout12/cycle12.npz','solo12/passive12.py','drift12/route12.py','transfer12/adaptive12.py','sprint12.py']
    for p in [P11/'src'/n for n in prior]+[D/n for n in new]:
        data=p.read_bytes()
        if p.suffix=='.py':data=data.decode('utf-8-sig').replace('\r\n','\n').encode()
        if p.name=='route12.py':
            data=patch(data.decode(),'actor.unseen or not k.ring or k.bridge or not 12 <= len(k.floor) <= 16',
                'not k.ring or k.bridge or (not actor.unseen and not 12 <= len(k.floor) <= 16)').replace('known ring kitchen','ring kitchen').encode()
        (S/p.name).write_bytes(data)
        names.add(p.name)
    dispatch=(P11/'src/dispatch11.py').read_text(encoding='utf8')
    dispatch='''"""Select a recovery method from the visible layout and recent behaviour."""
from decision10 import kind
import route12
import passive12
import loading11
import adaptive12

def supply'''+dispatch.split('def supply')[1].split('def respond')[0]+'''def respond(a,z,h,original):
    if not a.unseen and kind(a.k)==1:
        return supply(a,z,h,original)
    if a.k.ring:
        return route12.recover(a,z,h,original)
    via=passive12.propose(a,z,h)
    if via is not None:return via
    if loading11.divided(a.k):
        via=loading11.propose(a,z,h)
        if via is not None:return via
    baseline=original(a,z,h)
    if not a.unseen:return baseline
    action=adaptive12.apply(a,z,h,baseline,3)
    if action is None or action==baseline:return baseline
    a.last=a.generic.last=action
    a.bridge.clear()
    a.generic.plan.clear()
    a.generic.solo.clear()
    a.reference.prev=None
    a.reference.plan.clear()
    return action
'''
    (S/'dispatch12.py').write_bytes(dispatch.encode())
    names.add('dispatch12.py')
    sub=patch((S/'submission.py').read_text(encoding='utf8'),'from handoff8 import Team','from joint11 import Team\nimport routes10\nimport sync12\nimport sprint12')
    sub=patch(sub,'        root = Path(artifact_dir)','''        root = Path(artifact_dir)
        self.bonus = load_library(root / "extra10.npz")
        self.cycle = load_library(root / "cycle12.npz")''')
    sub=patch(sub,'            self.plan = connect(self.k, encode(self.k, obs), entries)','''            self.plan = connect(self.k, encode(self.k, obs), entries)
            board = tuple(map(tuple, obs["objects"]))
            extra = agent.bonus.get(board)
            if extra:
                self.plan = routes10.improve(self.k, encode(self.k, obs), self.plan, extra)
            extra = agent.cycle.get(board)
            if extra:
                self.plan = sync12.improve(self.k, encode(self.k, obs), self.plan, extra)''')
    sub=patch(sub,'    def act(self, obs):','''    def act(self, obs):
        k = self.k
        if (not self.active and obs["remaining"] <= 55 and not k.feed and not k.bridge
                and (k.ring or (len(k.onions) == 1 and terrain(k)))):
            variant = 4 if k.ring else 2
            return sprint12.choose(self, obs, encode(k, obs), variant, Episode.original_act)
        return self.original_act(obs)

    def original_act(self, obs):''')
    sub=patch(sub,'import sprint12','import sprint12\nfrom passive12 import terrain')
    (S/'submission.py').write_bytes(sub.encode())
    a=patch((S/'responder.py').read_text(encoding='utf8'),'import service8','import service8\nimport decision10\nimport dispatch12')
    a=patch(a,'    def policy(self, z, remaining):','''    def policy(self, z, remaining):
        return dispatch12.respond(self, z, remaining, Responder.previous_policy)

    def previous_policy(self, z, remaining):''')
    a=patch(a,'        return action\n\n    def _react','        return decision10.apply(self,z,remaining,action)\n\n    def _react')
    (S/'responder.py').write_bytes(a.encode())
    (S/'manifest.txt').write_bytes(('\n'.join(sorted(names))+'\n').encode())
    proc=subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],capture_output=True,text=True,check=True)
    (R/'logs/manifest.txt').write_bytes(proc.stdout.encode())
    sig=freeze(S)
    save(R/'logs/integration.json',dict(archive=sig,base=old,script=sha(Path(__file__)),files={n:sha(S/n)for n in sorted(names)}))
    print(sig,len(names),(R/'oj.zip').stat().st_size)
