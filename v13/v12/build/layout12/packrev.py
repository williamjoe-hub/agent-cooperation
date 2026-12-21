from pack12 import *
g,p,a,t=new_entries(6,'win6.dat')
g,u,v,w=new_entries(6,'out6-2.dat')
candidates=p+u,a+v,t+w
size=max(map(len,a+v))
np.savez(D/'cycle12.npz',board0=np.array(g,dtype='i2'),poses0=np.array(p+u,dtype='i2'),move0=np.array([row+[28]*(size-len(row))for row in a+v],dtype='i2'),orders0=np.array(t+w,dtype='i2'))
