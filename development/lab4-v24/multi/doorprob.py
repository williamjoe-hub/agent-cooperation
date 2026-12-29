"""Visible state sensitivity in independently trained development partners."""
import mbench as m
from policy_lib import feature_tensor
import numpy as np
from itertools import product
P=m.partner('22_0',[1],1)
k=m.kitchen(m.initial(m.public()[9],4))
def dist(z,t):
    o=m.decode(k,z,t)
    p=P.p
    x=feature_tensor(o,1).reshape(-1).astype(np.float32)
    x=np.tanh(x@p[0]+p[1]);x=np.tanh(x@p[2]+p[3])
    y=(x@p[4]+p[5])/P.temp
    prob=np.exp(y-y.max()).astype(float)
    return prob/prob.sum()
if __name__=='__main__':
 for hand,stock in [(1,()),(5,()),(1,((58,5),)),(1,((41,5),)),(1,((39,5),))]:
    print('h',hand,stock)
    for cell,dir in [(49,2),(48,3),(48,2),(47,3)]:
        values=[]
        for co in [40,49,50,31,51,52,22,13,42,34]:
            if co==cell:continue
            for hd in range(4):
                t=dist((4*co+hd,4*cell+dir,hand,1,(23,23),stock),100)
                values.append((float(t[2] if cell==49 else t[3]),co,hd))
        values.sort(reverse=True)
        print(cell,dir,' '.join('%4.3f-%d-%d'%v for v in values[:4]))

