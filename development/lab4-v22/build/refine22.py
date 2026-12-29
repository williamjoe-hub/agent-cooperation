"""V22-R adds single-pot decisions, with stricter evidence on two public boards."""
from lab22 import *
from dynamics import initial
import shutil,subprocess
F=R/'revised';S=F/'src'
def make():
    p=R/'src'
    assert freeze(p)==read(R/'logs/integration.json')['archive']
    S.mkdir(exist_ok=True,parents=True)
    shutil.copytree(p,S,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    shutil.copy(R/'public-maps.json',F)
    (F/'logs').mkdir(exist_ok=True)
    script=(p/'service22.py').read_text(encoding='utf8')
    target='    err=r.error()'
    assert script.count(target)==1
    script=script.replace(target,'''    err=r.error()
    if m==5:
        # Only switch on sustained, low-error predictions of one style.
        if r.n<48 or err>.078 or r.clan!=0:return keep()
    if m==1:
        # An early chance match creates a misleading division of labor.
        if r.n<36:return keep()
        if err<=.112:
            if r.clan!=0 or err>.087:return keep()
        elif r.prob[2]-max(r.prob[:2])>-6.0 or r.items<4 or err>.38:return keep()''')
    (S/'service22.py').write_bytes(script.encode())
    s=(D/'tiny22.py').read_text(encoding='utf8').replace('from detect20 import evidence','')
    s=s[:s.index('def choose(')]+'''@lru_cache(1)
def load(path):
    with np.load(path,allow_pickle=False) as f:
        return {tuple(map(tuple,f['layout'])):{n:(f[n],f[n+'act'])for n in ('cool','bring','macro')}}

def choose(e,obs,old):
    if not hasattr(e,'watch22'):e.watch22=Belief()
    r=e.watch22
    z=encode(e.k,obs)
    r.update(e.k,z,e.role)
    def keep():return r.sent(old(e,obs))
    if r.stall>=7 or r.repeat>=4 or r.freeze>=24 or r.n<9:return keep()
    style=min(range(3),key=r.mistake.__getitem__)
    tag='bring' if style==1 else 'cool'
    if r.error()>.115:
        if r.n>25 and r.error()>.40:return keep()
        tag="macro"
    u=lookup(e.single22[tag],state_key(e.k,z,e.role,int(tag=='macro')),obs['remaining'])
    if u is None or r.repeat>=2 and r.last==u and u!=4:return keep()
    r.decisions+=1
    e.exchange.clear()
    e.response.reset_motion()
    return r.sent(u)
'''
    (S/'single22.py').write_bytes(s.encode())
    arrays={'layout':np.array(initial(public()[0],1)['objects'],'i1')}
    for tag,num in [('cool',0),('bring',0),('macro',1)]:
        f=D/'train'/f'{tag}0_{num}.data'
        assert sha(f)==read(f.with_suffix('.json'))['data']
        x=np.fromfile(f,'u8,u4,u4')
        assert np.all(x['f0'][1:]>x['f0'][:-1]) and x['f1'].max()<=5
        arrays[tag]=np.ascontiguousarray(x['f0']);arrays[tag+'act']=x['f1'].astype('u1')
    np.savez(S/'single22.npz',**arrays)
    source=(p/'submission.py').read_text(encoding='utf8').replace('import service22,','import single22, service22,')
    source=source.replace('        self.pass22 = agent.pass22','''        self.pass22 = agent.pass22
        self.single22 = agent.onepot22.get(tuple(map(tuple,obs["objects"])))''')
    source=source.replace('            if self.config22 is not None:', '''            if self.single22 is not None:
                return single22.choose(self,obs,Episode.v19act)
            if self.config22 is not None:''')
    source=source.replace('        root = Path(artifact_dir)','''        root = Path(artifact_dir)
        self.onepot22 = single22.load(root / "single22.npz")''')
    (S/'submission.py').write_bytes(source.encode())
    names=sorted((p/'manifest.txt').read_text().splitlines()+['single22.py','single22.npz'])
    (S/'manifest.txt').write_bytes(('\n'.join(names)+'\n').encode())
    subprocess.run([sys.executable,'-E','-B',str(S/'freeze.py')],check=True,stdout=subprocess.DEVNULL)
    sig=freeze(S)
    changed=[n for n in names if not(p/n).exists()or sha(p/n)!=sha(S/n)]
    assert set(changed)=={'single22.py','single22.npz','submission.py','service22.py'}
    stats=dict(archive=sig,prior=freeze(p),changed=changed,boards=[0,1,5],compressed=(F/'oj.zip').stat().st_size,
        expanded=sum((S/n).stat().st_size for n in names),files=len(names),single=len(arrays['cool'])+len(arrays['bring'])+len(arrays['macro']))
    print(stats,flush=True)
    save(F/'logs/integration.json',dict(stats,hashes={n:sha(S/n) for n in names},script=sha(Path(__file__))))
if __name__=='__main__':make()
