"""Generate training and paired-screening wrappers on the same simulator as terrain29."""
from pathlib import Path
b=Path(__file__).resolve().parent
def edit(src,dst,*pairs):
    text=(b/src).read_text(encoding='utf8')
    for old,new in pairs:
        assert old in text,old
        text=text.replace(old,new)
    (b/dst).write_text(text,encoding='utf8',newline='\n')
edit('geocore29.hpp','jointcore29.hpp',('NIN+128','NIN+384'),('    int features(const World&z',(b/'jointtimes29.inc').read_text(encoding='utf8')+'\n    int features(const World&z'),('assert(n==NX29);','n=work29(z,i,t,x,h,n);assert(n==NX29);'))
edit('council29.hpp','jointsim29.hpp',('geocore29.hpp','jointcore29.hpp'))
edit('catalog29.py','jointcatalog29.py',('terrain29.dll','jointsim29.dll'),('896','1152'),('from route29','from joint29'),('dict(doors=', 'dict(choke=[2],doors='))
edit('terrain29.py','jointtrain29.py',('catalog29','jointcatalog29'),('terrain29.dll','jointsim29.dll'),('896','1152'),
    ("BUILD/'geocore29.hpp'","BUILD/'jointcore29.hpp',BUILD/'jointtimes29.inc',BUILD/'jointsim29.hpp',BUILD/'joint29.py'"),('adjust[:-128]','adjust[:-256]'))
edit('geoparity29.py','jointcheck29.py',('catalog29','jointcatalog29'),('from route29 import Pilot','from joint29 import Planner as Pilot'),('route29.py','joint29.py'))
edit('worldscore29.py','jointscore29.py',('catalog29','jointcatalog29'),('council29.dll','jointsim29.dll'),('896','1152'),("WORK/'studies'/'geo'","WORK/'studies'/'jointscore'"))

