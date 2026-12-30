from meta30 import *
from collections import Counter
def analyze(source,layout,m):
 k,g,idx=problems(m,layout,0)
 line=min(Path(source).read_text().splitlines(),key=lambda s:int(s.split()[3]))
 j,s,t,d,r,cmd=line.split()
 z=(*list(idx.values())[int(j)][0],1,1,(23,23),())
 counts=Counter();last=[(z[0],0),(z[1],0)];idle=[];rows=[[],[]];holds=[]
 for t,c in enumerate(cmd,1):
    acts=divmod(ord(c)-48,6);after,r=step(k,z,*acts)
    for i,a in enumerate(acts):
        if a!=5:continue
        p=z[i];x=p//4%k.w;y=p//4//k.w;q=p//4+(-k.w,k.w,1,-1)[p%4]
        char=PUBLIC[m]['grid'][q//k.w][q%k.w]
        item={1:'.',3:'o',5:'p',9:'s'}
        location=f'{q%k.w}{q//k.w}'
        if char=='W':counts[(location,f'{x}{y}',item[z[i+2]],item[after[i+2]])]+=1
        label=char+(location if char in 'WP' else '')+item[after[i+2]]
        l,u=last[i];dt=t-u-distance(k,p)[l]-1
        if dt:idle.append((i,t,dt,label))
        last[i]=(p,t);rows[i].append(f'{t}{label}'+(f'({x}{y})' if char=='W'else ''))
    holds.append(after[5]);z=after
 print('starts',list(idx.values())[int(j)][0],d,'idle',idle,'shelves',counts)
 for row in rows:print(' '.join(row[-35:]))
 print('peak',max(map(len,holds)),set(h for h in holds if len(h)==max(map(len,holds))))
if __name__=='__main__':analyze(next(HERE.glob(sys.argv[1])),sys.argv[2],int(sys.argv[3]))
