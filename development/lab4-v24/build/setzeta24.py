"""Package the first merged double stove and within-episode controller."""
from lab24 import *
def write(p,s):p.write_text(s,encoding='utf8',newline='\n')
folder=D/'zeta';folder.mkdir(exist_ok=True)
for n in ('router24.py','specialist24.py'):write(folder/n,(D/'epsilon'/n).read_text())
s=(D/'epsilon/guide24.py').read_text()
s=s[:s.index('    if m==1:')]+"""    if m==1:
        if g==2:return 10
        if g==1 and p[4]>.55:return 13
    if m==6:
        if g==2:return 10
        if g==1:return -1
"""+s[s.index('    return fallback()'):]
s=s.replace("e.expert24.get(g,{})","e.expert24[g]")
write(folder/'guide24.py',s)
mix=read(D/'epsilon.json')
save(D/'zeta.json',mix)
s=(D/'packepsilon24.py').read_text().replace("D/'epsilon'","D/'zeta'")
s=s.replace("from early24 import Team","from duet24 import Team").replace("R/'newself/release/early24.py',","R/'newself/release/early24.py',R/'newself/release/duet24.py',")
s=s.replace("R/'shortcuts/release/extended/shortcuts24.npz'","D/'double/trial2/shortcuts24.npz'")
s=s.replace("    (src/'submission.py').write_text",'''    from routetest24 import validate
    validate(src,model)
    (src/'submission.py').write_text''')
write(D/'packzeta24.py',s)
