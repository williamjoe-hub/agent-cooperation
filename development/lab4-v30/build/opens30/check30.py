from meta30 import *

def covered(m,pools=('shortcuts24','anchors29')):
    k,board=spec(m);cases=set()
    g={5:13,6:17,7:15,9:14}[m]
    for file in pools:
        path=Path(file) if Path(file).suffix else SRC/(str(file)+'.npz')
        count=len(cases)
        opts=load_library(path).get(board,())
        for (u,v),orders,plan in opts:
            if len(orders)<g:continue
            limit=400-orders[g-1]
            for a,da in distance(k,u).items():
                if da>limit:continue
                for b,db in distance(k,v).items():
                    if db>limit or a//4==b//4 or (a,b) in cases:continue
                    q=route(k,(a,b),(u,v),limit)
                    if q is not None:cases.add((a,b))
        print(file,len(cases)-count,len(cases),flush=True)
    return cases
def readrows(name):
    rec=json.loads(name.with_suffix('.json').read_text(encoding='utf8'))
    m=rec['m'];g=rec.get('goal',15)
    k,layout,data=problems(m,rec['geo'],g)
    lines=name.with_suffix('.out').read_text(encoding='ascii').splitlines()
    assert len(lines)==len(data)
    for j,(line,poses) in enumerate(zip(lines,data.values())):
        ix,_,_,due,_,*cmd=line.split();d=int(due);assert int(ix)==j
        if d<=400:yield poses,cmd[0],d
def test(m):
    print('m',m)
    known=covered(m);union=set()
    for name in sorted(OLD.glob(f'full{m}_*.json')):
        rec=json.loads(name.read_text())
        if rec['success']==0 or rec['total']!=16*len(spec(m)[0].floor)*(len(spec(m)[0].floor)-1):continue
        for poses,cmd,d in readrows(name):
            union.update(poses)
    print('old', len(union),'lost',len(known-union),'missing',len(union-known))
    for name in sorted(HERE.glob(f'm{m}_*.json')):
        new={p for poses,cmd,d in readrows(name)for p in poses}
        print(name.name,'new',len(new-known),'net',len(new-union))
        union.update(new)
if __name__=='__main__':
    for m in sys.argv[1:]:test(int(m))
