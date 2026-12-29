from lab25 import *
act=D/'act'
cpp=(act/'roam26.cpp').read_text().split('EXEC25(NIN')[0].replace('#define NIN CORE_IN','#define NIN AUX26').replace('NIN=480,NA=18','NIN=720,NA=18,CORE_IN=480')
cpp+=(act/'look26.h').read_text().replace('Canto','Roam')
(act/'delta26.cpp').write_text(cpp)
with np.load(act/'straitplus/net3360.npz')as x:
    p={k:x[k] for k in x.files}
p['A']=np.pad(p['A'],((0,240),(0,0)))
np.savez_compressed(act/'delta_init.npz',**p)

