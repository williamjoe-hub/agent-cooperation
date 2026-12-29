from pathlib import Path
import sys,json,glob,numpy as np
D=Path(__file__).resolve().parent
def show(path,idx=0,start=0,end=400,all_=False):
    traj=json.loads(path.read_bytes())[idx]
    print(path.name,idx, sum(t[8]for t in traj))
    def item(v):return " . o d   S"[v]
    def face(f):return "^v><"[f%4]
    def act(a):return "^v><.! "[a]
    for t in range(start,end):
        s,q,h,g,p,its,u,v,n,tag,pb,like=traj[t]
        if all_ or (u==5 or v==5) and t<399 and traj[t+1][2:4]!=[h,g] or t in (start,end-1):
            st=' '.join(str(c)+item(x)for c,x in its)
            print(f'{t:3} {s//4:2}{face(s)}{item(h)}{act(u)} {q//4:2}{face(q)}{item(g)}{act(v)}   {p[0]:2} {p[1]:2}   {st:23} {n or " "}  {tag if tag is not None else ""}')
def summary(f):
    for path in sorted(D.glob(f+'/*.json')):
        if '.t' in path.name:continue
        row=json.loads(path.read_bytes())
        print(path.name, row['orders'],np.mean(row['stats'],axis=0).round(1).tolist())
if __name__=='__main__':
    if len(sys.argv)==2:summary(sys.argv[1])
    else:show(D/sys.argv[1],*map(int,sys.argv[2:]))
