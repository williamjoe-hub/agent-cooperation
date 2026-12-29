from compare import *
def rows(selection,group,n,v):
    for j in ranges(selection):
        tests=0;amt=0;delta=0
        for p in group.split(','):
            who=partner(j,p)
            src=load(j,who,n,CONTROL)
            dst=load(j,who,n,v)
            if not src or not dst:continue
            tests+=2*n
            amt+=sum(src['scores'])
            delta+=sum(dst['scores'])-sum(src['scores'])
        if not tests:continue
        board=src['layout']['grid']
        w=len(board[0])
        floor={y*w+x for y,row in enumerate(board)for x,c in enumerate(row)if c==' '}
        objs=lambda key:[y*w+x for y,row in enumerate(board)for x,c in enumerate(row)if c==key]
        O,B,P,X=map(objs,'OBPX')
        dirs=(-w,w,1,-1)
        poses=lambda x:tuple(z for a in x for d in dirs for z in (a+d,)if z in floor)
        def dist(u,v):
            reach=set(poses(u));target=set(poses(v))
            for d in range(50):
                if reach&target:return d+2
                reach.update({p+x for p in reach for x in dirs if p+x in floor})
            return 99
        def cut(a,b):return max([0]+[dist(a,b)-dist(a,[c])-dist([c],b)for c in objs('W')if len(poses([c]))>=2])
        costs=[dist(O,[p])for p in P]
        service=[dist(B,[p])+dist([p],X)for p in P]
        op=dist(O,P);sx=dist(P,X)
        candidate=sum(len(poses([c]))>1 for c in O+B+P+X)
        reach=sum(1 for p in floor if sum(p+d in floor for d in dirs)==1)
        def cross(f,g):
            cuts=[]
            for y in floor:
                near={m for m in floor if any(m+d in f for d in dirs)}-{y}
                target={m for m in floor if any(m+d in g for d in dirs)}-{y}
                if not near or not target:continue
                reached=set(near); frontier=list(near)
                for t in frontier:
                    for u in dirs:
                        p=t+u
                        if p in floor and p not in reached and p!=y:reached.add(p);frontier.append(p)
                if not target&reached:cuts.append(y)
            return len(cuts)
        xx=(cross(O,X),cross(O,P),cross(B,P),cross(P,X))
        print(f'{j:3d} {amt/tests:5.2f} {delta:+3d} {delta/tests:+.2f} OP{costs} svc{service} OX{dist(O,X):2d} cut{cut(O,P)}/{cut(P,X)} flex{candidate} dead{reach} {xx}')
if __name__=='__main__':
    js,pools,v=sys.argv[1:4]
    rows(js,pools,2,v)
