from lab25 import *
s=(D/'march26.py').read_text()
s=s.replace("if e.surface24 in (None,6,9):return old(e,o)","""if e.surface24 in (None,9):return old(e,o)
    if not hasattr(e,'test26'):
        import sys
        sys.path.insert(0,str(Path(__file__).parents[1]/'rooms/release/agent'))
        e.test26=True""")
a=s.index('        stuck=w.still');b=s.index('\ndef expert',a)
s=s[:a]+'''        stuck=w.still>=14 or w.dry>=27 or w.nochange>=24
        if a.side:
            if warm>.81 or warm>.43 and stuck:return 'ladle1920',1
        elif ((warm>.94 and t>=21 and bad>=max(4,.19*t))or ((stuck and w.dry>=18 or w.stats[1][9]>3 and w.dry>=16) and warm>.28)):
            if stuck or t>=50 and w.dry>=18:return 'ladle1920',0

LOOKUP={1:('saucer400',1),3:('tart800',0),5:('fountain1200',1),6:('clover800',1),7:('arcade800',0)}

def forecast(m,a,w,p,t,v,stall):
    if m not in LOOKUP:return
    rule,bc,warm,pg,cold=map(float,p)
    if t<15 or min(w.bad)<max(3,.14*t) or w.strong(7):return
    if v==1 and pg<.20 and (warm>.68 or t>=29 and warm>.44 and cold<.10):return LOOKUP[m]
    if v==2 and pg<.20 and (warm+bc>.72 and rule<.22 or warm>.52 and stall):return LOOKUP[m]
    if v==3 and pg<.14 and (warm>.87 and t>=21 or stall and warm>.48):return LOOKUP[m]
    if v==4 and pg<.30 and (warm+bc>.6 and rule<.21 or t>=21 and warm>.33 and stall):
        return ('millpond1200',1) if m==7 else LOOKUP[m]
''' +s[b:]
s=s.replace('    if m==0 and warm','    hint=forecast(m,a,w,p,t,v,stall)\n    if hint:return hint\n    if m==0 and warm').replace('if m==7 and v==1 and pg>', 'if m==7 and pg>').replace('if v==1 and pg>.81 and last','if pg>.81 and last').replace('if m in (0,7) or (m==5 and v==2):','if m in (0,7):')
s=s.replace('    if not hasattr(a,\'guess\'):','''    if m in LOOKUP:
        if not hasattr(a,'pilot'):
            from look26 import Partner
            a.pilot=Partner(e.k,z,i)
        elif t:a.pilot.note(z,w.last,t)
    if not hasattr(a,'guess'):''')
s=s.replace("                if getattr(a,'refined',False)and hasattr(a,'motor'):","""                if len(p[0])==576:
                    x=choose(a.pilot,z,t,p,a.shake)
                elif getattr(a,'refined',False)and hasattr(a,'motor'):""")
s=s.replace("                if m==8 and t-a.first>31 and w.dry>=29 and w.nochange>=14 and not hasattr(a,'retry'):\n                    a.retry=True;a.policy='span1920';a.shake=1;a.pick=-1\n","")
s=s.replace('repair(e,o,tune(e,o,y,2))','repair(e,o,y if m==8 and getattr(a,"refined",False)else tune(e,o,y,2))')
(D/'hike26.py').write_text(s)

