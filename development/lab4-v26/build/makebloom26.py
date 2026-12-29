from lab25 import *
s=(D/'paths26.py').read_text()
s=s[:s.index('LOOKUP=')]+'''from waves26 import Coast
LOOKUP={1:('saucer2000',1),3:('tart1600',0),4:('spinner2000',1),5:('fountain1600',1),6:('clover2000',1),7:('arcade1600',1)}
GROVE={1:('saucer400',1),3:('tart800',0),5:('fountain1200',1),6:('clover800',1),7:('millpond1200',1)}

def forecast(m,a,w,p,t,v,stall):
    table=GROVE if v in (2,4) else LOOKUP
    if m not in table or t<15 or min(w.bad)<max(3,.14*t) or w.strong(7):return
    rule,bc,warm,pg,cold=map(float,p)
    if pg>.205 or rule>.23 or cold>.32:return
    if warm+bc<.60 and not (warm>.38 and stall):return
    other,student,trained=a.reader.posterior(a.k,w.old,a.i,t,w,a.weights('coast'))
    if v in (1,2):
        if trained>.72 and (warm>.3 or t>=21):return table[m]
    if v in (3,4):
        if t<=82 and (trained>.87 or trained>.46 and warm>.64) and student<.45:return table[m]
    if v==5:
        if trained>.45 and t>=21 and bc<.43 and warm>.49:return table[m]
    if v==6:
        if (warm>.68 or t>=29 and warm>.5 and cold<.10):return table[m]

''' + s[s.index('def expert('):]
s=s.replace('    if not getattr(a,\'refined\',False) and t<=(249 if m==8 else 220):a.guess.watch(e.k,z,i,t,w.last)', '''    if not getattr(a,'refined',False) and t<=(249 if m==8 else 220):
        if m in LOOKUP:
            if not hasattr(a,'reader'):
                a.reader=Coast()
                a.guess=a.reader.a
                a.weights=weights
            a.reader.watch(e.k,z,i,t,w,weights('moves'))
        else:a.guess.watch(e.k,z,i,t,w.last)''')
s=s.replace("    def path(name):", """    def path(name):
        if name=='coast':return Path(__file__).parent/'clues/coast64.npz'
        if name=='moves':return Path(__file__).parent/'clues/moves.npz'""")
(D/'bloom26.py').write_text(s)

