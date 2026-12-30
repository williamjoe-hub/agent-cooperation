"""Independent shortest-path audit: step in the floor graph and face each wall."""
from setup30 import *
from pierboard30 import layout
from transitmap30 import table,TASKS,geometry
from atlasmake30 import nc
from collections import deque
def bfs(k,pose,load,task):
    cells=geometry(k)[0]
    walls={c:1<<i for i,c in enumerate(cells[5:9]) if c>=0}
    dirs=(-k.w,k.w,1,-1)
    todo=deque()
    first=(pose,load,*task)
    seen={first}
    todo.append((first,0))
    while todo:
        args,d=todo.popleft()
        s,h,a,b=args
        if not (a or b):return d
        d+=1
        for n in k.moves[s][:4]:
            key=(n,h,a,b)
            if key not in seen:seen.add(key);todo.append((key,d))
        c=s//4+dirs[s%4]
        key=None
        if c==cells[0] and h<16:key=(s,h+16,a,b)
        if c==cells[2] and h>=16 and a:key=(s,h-16,a-1,b)
        if c==cells[3] and h>=16 and b:key=(s,h-16,a,b-1)
        if c in walls and bool(h&walls[c])!=(h>=16):
            key=(s,h^16^walls[c],a,b)
        if key and key not in seen:
            seen.add(key);todo.append((key,d))
    return 250
def inspect(m):
    k=layout(public()[m] if m<10 else nc.terrain(m))[0];tab=table(k)
    rng=np.random.default_rng(21712+m)
    for i,task in enumerate(TASKS):
        s=int(rng.choice(list(k.moves)))
        mask=int(rng.integers(32))
        g=bfs(k,s,mask,task)
        assert g==tab[mask,s,i],(m,s,mask,i,g,tab[mask,s,i])
    print('BFS',m,len(TASKS),'correct',flush=True)
if __name__=='__main__':
    for a in sys.argv[1:]:inspect(int(a))
