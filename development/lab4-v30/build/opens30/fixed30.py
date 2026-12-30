from meta30 import *
def solve(m):
 k,board=spec(m)
 for file in ('skills','shortcuts24'):
  pool=load_library(SRC/(file+'.npz')).get(board,())
  if not pool:continue
  targets,orders,plan=max(pool,key=lambda a:(len(a[1]),-a[1][-1]))
  z=tuple(x if x>=0 else -4*x for x in targets)+(1,1,(23,23),())
  acts=[[],[]];ts=[[],[]]
  print('m',m,'p',targets,'orders',orders)
  for t,mm in enumerate(plan,1):
   n,r=step(k,z,*mm)
   for i,b in enumerate(mm):
    if b!=5:continue
    a=z[i];w=k.w;c=(a//4+(-w,w,1,-1)[a%4]);f=PUBLIC[m]['grid'][c//w][c%w]
    acts[i].append(str(t)+f+(str(c%w)+str(c//w)if f in 'PW'else '')+{1:'.',3:'o',5:'p',9:'s'}[n[i+2]])
    if f=='P' and z[i+2]==5:ts[k.pots.index(c)].append(t)
   z=n
  print('pickups',ts)
  for row in acts:print(' '.join(row[:45]))
for m in map(int,sys.argv[1:]):solve(m)
