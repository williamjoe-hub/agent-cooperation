from blocked import *
def jam(name,tag,mode,j,t):
    data,traces=source(name,tag,mode)
    k=kitchen(initial(MAP,5));peer=Instant(name,k)
    z=restore(traces[j][t],0);s,b,h,g,p,items=z
    print(name,t,z)
    block=b//4
    queue=reach(k,s,block)
    def rank(h,it,limit=4):
        vals=sorted([(round(leave(peer,(u,b,h,g,p,tuple(sorted(it))),t),6),u)for u in queue],reverse=True)
        return vals[:limit]
    print('same',rank(h,items,6),'empty',rank(1,items,6))
    holds={}
    for cell in k.counters:
        if cell not in journeys(k,s,block):continue
        if cell not in dict(items):
            if h==1:continue
            it=items+((cell,h),);w=1
        else:
            it=tuple((x,y)for x,y in items if x!=cell);w=dict(items)[cell]
        a=rank(w,it)[0]
        holds[cell]=a
    print('other',sorted(holds.items(),key=lambda a:-a[1][0])[:8])
    print('clean',rank(h,(),4),'clean1',rank(1,(),4))
    for first in [3,5,9]:
        print(first,rank(first,items,3))
if __name__=='__main__':
    for arg in sys.argv[1:]:
        name,tag,mode,j,t=arg.split('/')
        jam(name,tag,mode,int(j),int(t))
