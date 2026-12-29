"""Combine two population-weighted policies with episode records, plus passing lanes."""
from lab24 import *
def write(p,s):p.write_text(s,encoding='utf8',newline='\n')
folder=D/'eta';folder.mkdir(exist_ok=True)
for n in ('router24.py','specialist24.py'):write(folder/n,(D/'zeta'/n).read_text())
s=(D/'zeta/guide24.py').read_text().replace(
    'typ!=0 or w.clear.stand>=26',
    'typ==1 or typ==3 and p[4]>.33 or w.clear.stand>=22')
s=s.replace('if g==2:return 10\n        if g==1 and p[4]>.55:return 13','if g==2:return 10\n        if g==1 and p[4]>.55:return 13')
write(folder/'guide24.py',s)
s=(D/'roam24.py').read_text().replace('import express25,','import aisle25,express25,')
s=s.replace('    if where==3 and version in (0,1):return prior(e,obs)','')
s=s.replace('    spare24.pressure(k,z,i,w)',"""    if where in (1,3):
        if not hasattr(e,'aisle25'):e.aisle25=aisle25.History()
        e.aisle25.a=w.move
        action=aisle25.attempt(k,z,i,e.aisle25,h)
        if action is not None:
            spare24.pressure(k,z,i,w)
            w.seq=[]
            w.move=enact(e,action)
            return w.move
        if where==3:
            w.move=prior(e,obs)
            return w.move
    spare24.pressure(k,z,i,w)""")
write(folder/'roam24.py',s)
mix=read(D/'zeta.json')
for m in ['1','6']:mix[m]['10']='skill:6'
save(D/'eta.json',mix)
s=(D/'packzeta24.py').read_text().replace("D/'zeta'","D/'eta'")
s=s.replace("'express25.py','lazy25.py'","'express25.py','lazy25.py','aisle25.py'").replace("'freight24.py','station24.py'","'freight24.py','station24.py','united24.py'")
write(D/'packeta24.py',s)
