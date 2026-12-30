from meta30 import *
pools=[load_library(SRC/(p+'.npz')) for p in ('skills','extra10','cycle12','shortcuts24','anchors29')]
for m in range(10):
 k,board=spec(m)
 print('m',m,'floor',len(k.floor),'starts',PUBLIC[m]['starts'],'pots',len(k.pots))
 print('pools',[(len(pool[board]),max((len(d),-d[-1])for p,d,mv in pool[board]))if board in pool else '-'for pool in pools])
 if m in (0,1,2,3,4,8):print(*PUBLIC[m]['grid'],sep='\n')
