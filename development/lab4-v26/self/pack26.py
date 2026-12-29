"""Append independently replayed exact counter schedules to the public skill library."""
from verify25 import *
from old_public import lookup,plan
import hashlib,coord,routes10

def schedules3():
    doc=json.loads((WORK/'p3a.json').read_text())
    w=outputs('p3a')
    Q,A,R=read(3)
    out={}
    for i,states in doc['refs']:
        t,j=max((t,j)for t,j in states if t+w[j][2]<=400)
        moves=tuple(divmod(a,6)for a in A[i,:t].tolist())+w[j][4]
        pos=tuple(Q[i].tolist())
        out.setdefault(moves,pos)
    assert len(out)==1
    return [(p,moves)for moves,p in out.items()]

def init_rows(records,g):
    for i in range(len(records)//4):
        if np.array_equal(records[f'board{i}'],g):return i
    raise ValueError()

def main():
    records=dict(np.load(BASE/'shortcuts24.npz',allow_pickle=False))
    dst=WORK/'release';dst.mkdir(exist_ok=True)
    for m,rows in [(3,schedules3())]:
        k,g=public(m)
        j=init_rows(records,g)
        for p,moves in rows:
            z=(*p,1,1,(23,)*len(k.pots),())
            orders=[]
            for t,(a,b)in enumerate(moves):
                z,n=step(k,z,a,b);orders.extend([t+1]*n)
            assert len(orders)==records[f'orders{j}'].shape[1] and orders[-1]==len(moves)<=400
            for prefix,v in [('poses',list(p)),('orders',orders),('move',[6*a+b for a,b in moves]+[28]*(400-len(moves)))]:
                name=prefix+str(j)
                records[name]=np.vstack((records[name],np.array(v,dtype=records[name].dtype)))
    dst=dst/'shortcuts24.npz'
    np.savez_compressed(dst,**records)
    test=coord.load_library(dst)
    out={}
    for m in (3,):
        k,lib=lookup(m)
        _,g=public(m);Q,A,R=read(m)
        entries=lib[:3]+(test[g],)
        times=[]
        for v,(p,q)in enumerate(Q.tolist()):
            z=(p,q,1,1,(23,)*len(k.pots),())
            new=plan(k,z,entries);abold=tuple(divmod(a,6)for a in A[v].tolist())
            count=0
            for a,b in new[:400]:z,n=step(k,z,a,b);count+=n
            old=int(np.sum(R[v]<=400))
            assert count>=old
            diff=next((t for t,(a,b)in enumerate(zip(new,abold))if a!=b),400)
            times.append((p,q,old,count,diff))
        print('board',m,'start count',len(times),'old,new,first difference',Counter(x[2:]for x in times))
        out[m]=times
    (WORK/'public-validation.json').write_text(json.dumps(out,indent=1))
    print(dst.name,dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest())
if __name__=='__main__':main()

