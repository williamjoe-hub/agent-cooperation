"""Freeze V26 Swift v1 over the verified Beacon transfer and protected handoff policies."""
from assemble26 import build, D, R, sha, read, save
import re

def release():
    # Beacon's transfer and handoff code stays identical. The public policy uses
    # the separate single-episode observation model instead of the old gate.
    s=(D/'beacon26.py').read_text()
    s=s[:s.index('from waves26 import Coast')]+s[s.index('def expert('):]
    s=s.replace("    hint=forecast(m,a,w,p,t,v,stall)\n    if hint:return hint\n","")
    s=s[:s.index('    if m in LOOKUP:')]+s[s.index("    if not hasattr(a,'guess')"):]
    s=s[:s.index('        if m in LOOKUP:')]+"""        a.guess.watch(e.k,z,i,t,w.last)
"""+s[s.index("    if not e.active:\n        if not getattr(a,'refined'"):]
    start=s.index("                if len(p[0])==576:")
    end=s.index("getattr(a,'refined'",start)
    s=s[:start]+"                if "+s[end:]
    assert not any(k in s for k in ['LOOKUP','pilot','hint','forecast('])
    (D/'summit26.py').write_text(s,encoding='utf8')
    def include(add,script,net,get,adjust,content):
        script('signal26')
        script('swift26')
        s=get('swift26.py')
        # Only v1 was chosen. Do not leave references to unshipped checkpoints.
        s='\n'.join(l.replace('if v==1:return ','return ')for l in s.splitlines()
               if not any(w in l for w in ('if v==2:', 'if v==3:', 'if v==4:', 'and v in (3,4)', 'and v==4:')))+'\n'
        s=s.replace('def decide(m,e,q,t,w,v):','def decide(m,e,q,t):').replace('if decide(m,e,q,t,w,v):','if decide(m,e,q,t):')
        s=s.replace('old,params,v=1)','old,params)').replace('old,params,v)','old,params)')
        assert 'if v==' not in s and ' v in ' not in s
        adjust('swift26.py',s)
        maps=(1,3,4,5,6,7,9)
        keys=sorted(set(re.findall(r"'([a-z]+\d{3,})'",s)))
        for key in keys:
            if 'fit25_'+key+'.npz'not in content:net(key)
        for name in ['switch']+[f'grid{m}'for m in maps]:
            add(D/'signals'/f'{name}.npz',f'fit25_{name}.npz')
        s=get('submission.py')
        marker='    def act(self, obs):\n        root = self.root24\n'
        assert s.count(marker)==1
        s=s.replace(marker,'''    def act(self, obs):
        if self.surface24 in (1, 3, 4, 5, 6, 7, 9):
            import swift26
            def params(name):
                if name == "moves":
                    return self.root24 / "coast26_moves.npz"
                return self.root24 / ("fit25_" + name + ".npz")
            return swift26.play(self, obs, Episode.core26, params)
        return self.core26(obs)

    def core26(self, obs):
        root = self.root24
''')
        adjust('submission.py',s)
    build('summit',code='summit26',additions=include)
    p=R/'variants/summit'
    keys=['finish26','ship26','assemble26','swift26','signal26','summit26','beacon26','breakwater26']
    save(p/'freeze.json',dict(candidate='summit',archive=sha(p/'oj.zip'),source={k:sha(D/(k+'.py'))for k in keys},
        extended=read(p/'package.json')['sources']))
if __name__=='__main__':release()
