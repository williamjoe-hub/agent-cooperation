"""Freeze the final selection from the completed V24 experiments."""
from lab24 import *
from dump25 import export
def write(f,s):f.write_text(s,encoding='utf8',newline='\n')
folder=D/'final24'
folder.mkdir(exist_ok=True)
export('cooks25',['cross:500','market:600','piers:800'])
for f in sorted((D/'iota').glob('*.py')):
    s=f.read_text('utf8')
    if f.name=='router24.py':
        s=s.replace('import tureen24,','import cooks25, tureen24,')
        fragment="""    if m in (0,1,6):
        return s.sent(guide24.act(e,obs,old,m,specialist24,int(m==1)))"""
        assert s.count(fragment)==1
        s=s.replace(fragment,"""    if m in (1,4,6):
        def prior():
            if m==4:return specialist24.act(e,obs,old,m)
            return guide24.act(e,obs,old,m,specialist24,int(m==1))
        return s.sent(cooks25.invoke(e,obs,m,prior,root/'cooks25.npz'))
    if m==0:
        return s.sent(guide24.act(e,obs,old,m,specialist24,0))""")
    if f.name=='specialist24.py':
        test='        old=self.old;self.old=z'
        assert s.count(test)==1
        s=s.replace(test,'        if self.old is z:return\n'+test)
    write(folder/f.name,s)
s=(D/'deploy25.py').read_text('utf8')
a=s.index('def propose(');b=s.index('def invoke(')
s=s[:a]+'''def propose(e,m,w):
    s=e.sense24
    t=e.track24.t
    if t<10:return
    p=beacon24.score(e,s,e.track24,w)
    likely=p[4]+p[5]
    err=min(s.loss)
    if m==4:
        if t<12 or err<=.08*t or p[0]>.55 or err<2:return
        raw=(p[5]>.48 and p[5]>p[4] or
             p[5]>.20 and p[5]>p[4] and w.stat.features()[-1]>.07)
        warm=p[4]>.42 or p[4]>.22 and likely>.68
        if warm or raw:return 'market600'
        return
    if err<=.084*t or p[0]>.6 or err<2:return
    raw=p[5]>.44 or p[5]>.26 and p[5]>p[4] and w.stat.features()[-1]>.07
    warm=p[4]>.48 or p[4]>.23 and likely>.64 and not raw
    if m==1 and raw and not warm:return 'cross500'
    if m==6 and warm and not raw:return 'piers800'

'''+s[b:]
s=s.replace('path,version=0','path').replace('key=propose(e,m,w,mem,version)','key=propose(e,m,w)')
a=s.index('    if version<90:');b=s.index('    if not key:',a)
s=s[:a]+''.join(line[4:]for line in s[a:b].splitlines(True)[1:])+s[b:]
write(folder/'cooks25.py',s)
s=(D/'packiota24.py').read_text()
s=s.replace("    for filepath in (D/'iota')", """    include(files,[D/'option25.py',D/'nets/cooks25.npz'])
    for filepath in (D/'final24')""")
s=s.replace("    (src/'submission.py').write_text", """    with np.load(src/'cooks25.npz',allow_pickle=False)as nets:
        for name in ('cross500','market600','piers800'):
            for c,shape in zip('AaBbCc',((224,80),(80,),(80,48),(48,),(48,10),(10,))):
                p=nets[name+'_'+c]
                assert p.shape==shape and np.isfinite(p).all()
    (src/'submission.py').write_text""")
s=s.replace("ap.add_argument('--mix',default='candidate')","ap.add_argument('--mix',default='iota')").replace("q.add_argument('--mix',default='candidate')","q.add_argument('--mix',default='iota')")
write(D/'packfinal24.py',s)
