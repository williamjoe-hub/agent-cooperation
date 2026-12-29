"""Use a hysteretic rule gate and disable conflicting overrides in the multi-room controller."""
from lab24 import *
def write(p,s):p.write_text(s,encoding='utf8',newline='\n')
src=D/'theta'
folder=D/'iota'
folder.mkdir(exist_ok=True)
for f in src.glob('*.py'):
    s=f.read_text(encoding='utf8')
    if f.name=='router24.py':
        s=s.replace('tureen24.action(e,obs,gate,brigade24.action(e,obs,gate))','brigade24.action(e,obs,gate)')
        s=s.replace('    s,r=decide24.observe(e,obs,bank)', '''    if m in (4,6) and not e.active and hasattr(e,'books24'):
        s=e.sense24
        x=min(s.loss);t=e.track24.t;prob=sum(s.prob[:3])
        if getattr(e,'bias24',False):
            gate=x<=.129*t+1.0 and (t<38 or x<=.067*t+.3 or prob>=.26)
        else:
            gate=t>=11 and x<=.10*t and (prob>=.65 or x<=.045*t)
        e.bias24=gate
        if gate:
            g=16
            if m==4:
                delta=s.lp[1]-max(s.lp[0],s.lp[2])
                if delta>1.65:e.supplyMode24=15
                if delta<-.65:e.supplyMode24=16
                g=getattr(e,'supplyMode24',16)
            a=decide24.decision(e,encode(e.k,obs),6,e.expert24[g],obs['remaining'])
            if a is not None and s.frozen<6:
                s,r=decide24.observe(e,obs,bank)
                return s.sent(decide24.commit(e,a))
    s,r=decide24.observe(e,obs,bank)''')
    write(folder/f.name,s)
s=(D/'packtheta24.py').read_text().replace("D/'theta'","D/'iota'").replace("from routetest24 import validate","from routetest25 import validate")
write(D/'packiota24.py',s)
s=(D/'routetest24.py').read_text().replace('4:(3,4,5,10)','4:(3,4,5,10,15,16)').replace('6:(9,10)','6:(9,10,16)').replace('7:(4,6,9,10,11)','7:(4,6,9,10,11,13)')
write(D/'routetest25.py',s)
save(D/'iota.json',read(D/'theta.json'))
