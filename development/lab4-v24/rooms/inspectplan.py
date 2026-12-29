import sys,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
def decode(k):
    h=(1,3,5,9);a=k>>30;items=[]
    while a:
        items.append((a&63,5 if a&128 else 9 if a&64 else 3))
        a>>=8
    return (k>>22&255,k>>14&255,h[k>>12&3],h[k>>10&3],(k>>5&31,k&31),items)
def show(path):
    traj=np.fromfile(path,'u8,u4,u1,u1,u2')
    previous=0
    for t,(key,_,a,b,x) in enumerate(traj):
        s,q,h,g,pots,items=decode(int(key))
        if a!=5 and b!=5:continue
        if t+1<len(traj)and decode(int(traj[t+1][0]))[2:4]==(h,g):continue
        print(f'{t:3} {s//4:2} {h} {a}  {q//4:2} {g} {b}   {pots[0]:2} {pots[1]:2}   {items}')
if __name__=='__main__':show(D/sys.argv[1])
