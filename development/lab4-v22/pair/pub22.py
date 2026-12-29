from cases22 import *
from collections import Counter,defaultdict
from coord import distance,route
from pair22 import retime
m=json.loads((D.parents[1]/'lab4-v19/public-maps.json').read_bytes())[-1]
a=submission.Agent(S);a.reset([0],0)
obs=initial(m,1);e=submission.Episode(a,obs);board=tuple(map(tuple,obs['objects']))
k=e.k
entries=a.library[board]+a.bonus[board]
start,b,c=entries[-2]
def begin(start):return tuple(g if g>=0 else -4*g for g in start)+(1,1,(23,23),())
z=begin(start)
def replay(z,p,verbose=False):
    n=0;out=[]
    for i,(x,y) in enumerate(p):
        out.append((z,n))
        v,d=step(k,z,x,y)
        if verbose and 5 in (x,y):
            def item(j):
                if (x,y)[j]!=5:return '     '
                c=z[j]//4+(-k.w,k.w,1,-1)[z[j]%4]
                cell=board[c//k.w][c%k.w]
                return f'{"  C O BXP"[cell]}{c:2} {v[j+2]}'
            print(f'{i:3} {item(0)} {item(1)} {str(z[4]):8} {str(z[5]):12}')
        z=v;n+=d
    out.append((z,n))
    return out
if __name__=='__main__':replay(z,c,True)
