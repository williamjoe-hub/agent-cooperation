from merge30 import *
import itertools
def compact(m,names,out=None):
    k,board=spec(m);goal={5:13,6:17,7:15}[m]
    prior=covered(m)
    candidates={};raw=set()
    for name in names:
        for starts,cmd,d in readrows(name):
            raw.update(starts)
            x,y=starts[0];moves=tuple(divmod(ord(c)-48,6)for c in cmd)
            target=tuple(p if next(a[j]for a in moves if a[j]!=4)==5 else -(p//4)for j,p in enumerate((x,y)))
            old=candidates.get(target)
            if not old or old[0]>d:candidates[target]=(d,moves,(x,y),name.name)
    total=raw|prior;new=total-prior
    print('raw',len(raw),'prior',len(prior),'missing',len(prior-raw),'target',len(new),'candidate count',len(candidates),flush=True)
    allnew=set()
    subsets={};plans={}
    for i,(target,(d,moves,p,ref)) in enumerate(candidates.items()):
        slack=400-d;subset=set()
        for a,da in distance(k,target[0]).items():
            if da>slack:continue
            for b,db in distance(k,target[1]).items():
                if db>slack or a//4==b//4 or (a,b)in prior:continue
                if route(k,(a,b),target,slack)is not None:subset.add((a,b))
        if not subset:continue
        allnew.update(subset)
        if not subset.issubset(new):print('unseen',len(subset-new),flush=True)
        subsets[i]=subset
        orders=replay(k,(*p,1,1,(23,23),()),moves)
        assert len(orders)==goal and orders[-1]==d
        plans[i]=(target,tuple(orders),moves,p,ref)
    uncovered=allnew.copy();keep=[]
    assert new.issubset(allnew)
    while uncovered:
        j=max(subsets,key=lambda i:(len(subsets[i]&uncovered),-len(plans[i][2]),-i))
        keep.append(j);uncovered.difference_update(subsets[j])
    for j in keep[::-1]:
        if not allnew-set().union(*(subsets[i] for i in keep if i!=j)):keep.remove(j)
    keep=sorted(keep);pool=[plans[j]for j in keep]
    print('chosen',len(pool),collections.Counter(len(row[2])for row in pool),'coverage',len(allnew),'unseen',len(allnew-new),flush=True)
    if out is None:return
    with np.load(SRC/'anchors29.npz',allow_pickle=False)as old:archive={key:old[key]for key in old.files}
    index=next(i for i in range(len(archive)//4) if tuple(map(tuple,archive['board'+str(i)].tolist()))==board)
    n=len(pool);a=np.full((n,400),28,'u1');order=np.full((n,30),999,'i2');pos=np.zeros((n,2),'i2')
    for i,(target,orders,moves,p,ref)in enumerate(pool):
        pos[i]=p;a[i,:len(moves)]=[x*6+y for x,y in moves];order[i,:len(orders)]=orders
    for key,x in [('move',a),('poses',pos),('orders',order)]:
        label=key+str(index);archive[label]=np.concatenate((archive[label],x))
    np.savez_compressed(out,**archive)
    sig=hashlib.sha256(out.read_bytes()).hexdigest()
    print('archive',out.name,out.stat().st_size,'sha256',sig,flush=True)
    record={'sha256':sig,'sources':[n.name for n in names]}
    final=covered(m,('shortcuts24',out));assert final==prior|allnew
    before=selected(k,board);after=load_library(out)[board]
    rows=[];common=collections.Counter();counts=collections.Counter()
    start=time.perf_counter();result=[]
    for u,v in sorted(allnew):
        z=(u,v,1,1,(23,23),())
        old=before(z);new=routes10.improve(k,z,old,after)
        a,b=replay(k,z,old),replay(k,z,new)
        assert len(a)==goal-1 and len(b)==goal and b[-1]<=400,(u,v,a,b)
        prefix=next((j for j,(x,y)in enumerate(zip(old,new))if x!=y),min(len(old),len(new)))
        common[prefix]+=1;counts[b[-1]]+=1
        rows.append([u,v,len(a),len(b),b[-1]])
    print('verified',len(rows),'new rest',dict(counts),'prefix',dict(common),'seconds',round(time.perf_counter()-start,2))
    record[str(m)]=dict(added_entries=n,prior=len(prior),new_cases=len(allnew),new_total=len(final),starts=rows,first_diff=dict(common),finish=dict(counts))
    out.with_suffix('.json').write_text(json.dumps(record,indent=1))
if __name__=='__main__':
    items=[next(HERE.glob(x))for x in sys.argv[2:]]or [next(HERE.glob('m7_43ps-44s-45op-20o*2251*.json'))]
    compact(7,items,HERE/sys.argv[1]if sys.argv[1]!='-'else None)
