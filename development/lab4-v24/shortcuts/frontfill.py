from replay import *
from envelope import upper,schedules
from bundle import coverage,entry_key
def normalize_row(data):
    n,t,f,e=data
    delay=e[0][0]-1
    return n,t-delay,f,[(j-delay,i,p)for j,i,p in e]
def details(p):
    d=readtrail(p)
    if d[0]!=15:return
    k=env(7)
    n,t,f,e=normalize_row(d)
    print('record',p,'time',t,'flip',f,'first',e[:14])
    print('shelf3',[(t,i)for t,i,q in e if q==48])
    entry=makeplan(7,(n,t,f,e))
    if entry is None:
        print('invalid')
        return
    print('delivery',entry[1])
    Path('v_7_'+Path(p).stem+'_0.txt').write_text(packed(7,entry))
    _,_,a=e[0];tb,_,b=next(q for q in e if q[1]==1)
    old=upper(schedules())
    ia,ib=400-t,tb-1+400-t
    potential=upper([(f,a,b,ia,ib)])-old
    print('coverage gain optimistic',len(potential),f,a,b,ia,ib)
    print('ordered position pairs',collections.Counter((s//4,u//4) for s,u in potential))
if __name__=='__main__':
    for p in sys.argv[1:]:details(p)
