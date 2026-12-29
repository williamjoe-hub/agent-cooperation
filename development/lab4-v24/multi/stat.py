import json,sys
from pathlib import Path
from collections import Counter
def read(t,p,n,seed,mode,i):
 return json.loads((Path('cache')/f'{t}-{p}-{seed}-{n}-{mode}-{i}.json').read_bytes())
def stats(group):
 cfg=json.loads(Path(group+'.json').read_bytes())['opts']
 for p in cfg['names']:
  for mode in cfg['modes']:
   me=Counter();them=Counter()
   for i in (0,1):
    for row in read(cfg['map'],p,cfg['n'],cfg['seed'],mode,i):
     for t,(z,y) in enumerate(zip(row,row[1:])):
      for j,c in [(i,me),(1-i,them)]:
       s=z[j]//4; q=z[1-j]//4; a=z[6+j]; h=z[j+2]; w=y[j+2]
       if a==5 and h!=w:
        site=s+(-9,9,1,-1)[z[j]%4]
        if site==9:c['O']+=1
        elif site==52:c['D']+=1
        elif site==17:c['X']+=1
        elif site==6:c['P0'if h==3 else'S0']+=1
        elif site==32:c['P1'if h==3 else'S1']+=1
        else:c['<' if h==1 else '>']+=1
       if z[j]==y[j]and h==w:c['h']+=1
       if s%9<3:c['l']+=1
       if s%9==4:c['m']+=1
       if s%9>5:c['r']+=1
       if a<4 and (s+(-9,9,1,-1)[a])==q and y[j]//4==s:c['b']+=1
       if a==4:c['w']+=1
       if h==3:c['a']+=1
       if h==5:c['d']+=1
       if z[-4]==0:c['c0']+=1
       if z[-4]==1:c['c1']+=1
       if z[-4]==2:c['c2']+=1
   n=2*cfg['n']
   def val(c):
    return ' '.join(f'{c[k]/n:4.1f}' for k in 'O P0 P1 D S0 S1 X > < h b w l m r a d c0 c1 c2'.split())
   print(f'{p:8s} {mode:2} {(me["X"]+them["X"])/n:4.2f}',val(me));print(' '*16,val(them))
def detail(group,p,mode,i,l,limit):
 cfg=json.loads(Path(group+'.json').read_bytes())['opts']
 seq=read(cfg['map'],p,cfg['n'],cfg['seed'],mode,i)[l]
 def show(x,j):return f'{x[j]//4:2d}{"udrl"[x[j]%4]}{"-opx"[x[j+2]//2]}{"udrl.s"[x[j+6]]}'
 for t,x in enumerate(seq[:limit]):
  print(f'{t:3d} {show(x,i)} {show(x,1-i)}',*x[4],x[5],x[-4],x[-2],x[-1])
if __name__=='__main__':
 if len(sys.argv)==2:stats(sys.argv[1])
 else:detail(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))

