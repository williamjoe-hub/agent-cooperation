from pathlib import Path
P=Path(__file__).parent
for kind in ('strait','odyssey','light','wake'):
    key='arc'+kind
    src=(P/(kind+'host30.cpp')).read_text()
    assert 'PUBLIC int replay30' in src
    src=src.replace('PUBLIC int replay30','#include "portico30.h"\nPUBLIC int replay30')
    i=src.index('PUBLIC int replay30')
    j=src.index('{',i)
    src=src[:j+1]+'\n    Portico::build(g);'+src[j+1:]
    assert 'if(view)' in src
    src=src.replace('if(view)','if(t>=cut)a=Portico::intervene(g,z,a,mix);\n            if(view)')
    (P/(key+'host30.cpp')).write_text(src)
    src=(P/(kind+'score30.py')).read_text().replace(kind+'host30.dll',key+'host30.dll')
    (P/(key+'score30.py')).write_text(src)
for kind in ('odyssey','light'):
    src=(P/(('ody' if kind=='odyssey' else kind)+'fleet30.py')).read_text()
    for mod in ('strait','odyssey','light','wake'):
        src=src.replace(mod+'score30','arc'+mod+'score30')
    # The prefix identity and model SHA are unchanged, but caches are separate.
    src=src.replace("'rafts'","'portico'")
    (P/('arc'+kind+'fleet30.py')).write_text(src)

