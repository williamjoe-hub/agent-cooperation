from pierboard30 import layout
import mingle30 as mix
def board(spec):
    k,objects,geo=layout(spec)
    return k,objects,mix.local(k,geo)
