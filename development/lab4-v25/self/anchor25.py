"""Compute each compressed root's true envelope gain vs V24-R."""
from verify25 import *
def coverage(name):
    doc=json.loads((WORK/(name+'.json')).read_text())
    m=doc['m'];k,_=public(m)
    info=move_book(k,shelves(doc['setting']))
    rows=outputs(name)
    if doc['mode']=='open':
        dic={(int(x),int(y)):j for j,(x,y,*_)in enumerate(doc['queries'])}
        A,_,R=read(m)
        counts=Counter();wins=[]
        for idx,(a,b)in enumerate(A.tolist()):
            x,y=info[3][a],info[3][b]
            val=int((R[idx]<=400).sum())
            new=rows[dic[x,y]][0]
            if new>val:wins.append(idx)
            counts[new-val]+=1
        print(name,'starts',len(A),'gains',sum(max(d,0)*n for d,n in counts.items()),dict(counts),'example',wins[:6])
if __name__=='__main__':
    for key in sys.argv[1:]:coverage(key)

