import sys
from pathlib import Path
d=Path(__file__).parent
sys.path.insert(0,str(d.parent/'rooms/release/agent'))
from clockwork26 import control
def trial(e,o,old,v,more):
    def route(name):
        ep=more[int(name=='pantry')]
        return d/'act'/name/('net'+str(ep)+'.npz')
    return control(e,o,type(e).prior25,route,v)

