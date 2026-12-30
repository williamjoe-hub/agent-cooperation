"""Compile geometry and local partners for the primitive-action ring learner."""
from setup30 import *
from wheelgeo30 import order
from pierboard30 import tr,host,encode_net,L,PAD,seats
import mingle30 as mix
def board(spec):
    obs=tr.initial(spec,1819);k=tr.kitchen(obs)
    objects=np.array(obs['objects'],'i').ravel()
    atlas,pots,_=order(k)
    geo=np.zeros(PAD+L*324*L,'i')
    geo[0]=k.w
    geo[1:6]=[k.onions[0],k.plates[0],k.pots[pots[0]],k.pots[pots[1]],k.goals[0]]
    geo[6:10]=-1;geo[10]=len(objects);geo[11:15]=(-k.w,k.w,1,-1)
    geo[16:97]=atlas[114:195]
    for cell in k.floor:geo[16+cell]=7
    for s,walk in k.moves.items():geo[384+4*s:388+4*s]=walk[:4]
    assert 0<host().build_routes(geo.ctypes.data)<801
    geo=mix.local(k,geo)
    assert len(geo)==mix.GEO
    return k,objects,np.concatenate((geo,atlas))
if __name__=='__main__':
    import atlasmake30 as cat
    sizes=[]
    for m in [1,4,6]+[m for m in cat.catalogue()if m%5==1]:
        k,ob,g=board(public()[m] if m<10 else cat.nc.terrain(m))
        sizes.append(len(k.floor))
    print(len(sizes),len(g),min(sizes),max(sizes))
