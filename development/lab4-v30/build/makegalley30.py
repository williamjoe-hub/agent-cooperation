"""Generate each training, checking and development entry point from the matched memory model."""
from pathlib import Path
P=Path(__file__).resolve().parent
def do(name):
    x=(P/('wake'+name)).read_text('utf8')
    if name=='train30.py':
        x=x.replace("'wake30.h','makewake30.py'","'wake30.h','galley30.h','makegalley30.py'").replace('if len(w[\'A\'])==1408','if len(w[\'A\'])==1920')
        x=x.replace('in (896,1088)','in (896,1088,1408)').replace("p[k][:,:128]=0.","p[k][:,:w[k].shape[1]]=0.")
    elif name=='gpu30.py':
        x=x.replace("'wake30.h'","'wake30.h','galley30.h'").replace('1408','1920')
    elif name=='host30.cpp':
        x=x.replace('1408','1920').replace('#include "wake30.h"','#include "wake30.h"\n#include "galley30.h"')
        for dest in ('x+1920*n','x'):
            src='past.describe(g,z,'+dest+',cells);'
            assert x.count(src)==1
            x=x.replace(src,src+'galley::describe(g,z,'+dest+',cells);')
    elif name=='roll30.cu':
        x=x.replace('wake::DIM','galley::DIM')
        src='cur.past.describe(g,cur.z,x,cur.dest);'
        x=x.replace(src,src+'\n        galley::describe(g,cur.z,x,cur.dest);')
    else:x=x.replace('1408','1920').replace("name='wtest'","name='gtest'")
    for k in ('gpu','train','score','check','host','roll','grad','grid'):
        x=x.replace('wake'+k+'30','galley'+k+'30')
    x=x.replace('from wake30 import Pilot','from galley30 import Pilot')
    (P/('galley'+name)).write_text(x,'utf8')
if __name__=='__main__':
    for name in ('train30.py','gpu30.py','host30.cpp','roll30.cu','grad30.cu','grid30.py','check30.py','loop30.py','score30.py','verify30.py'):do(name)
    a=(P/'fleet30.py').read_text('utf8').replace('as wake,collections','as wake,collections,galleyscore30 as galley').replace('1408:wake','1408:wake,1920:galley')
    (P/'pierfleet30.py').write_text(a,'utf8')
    a=(P/'fleetTest30.py').read_text('utf8').replace('import wake30,','import galley30,wake30,').replace('in (wake30,','in (galley30,wake30,').replace('1408:wake30','1408:wake30,1920:galley30')
    (P/'galleyTest30.py').write_text(a,'utf8')
