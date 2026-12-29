"""Only for offline opportunity estimation on current development collaborators."""
from drive import *
from blocked import reach
def search(n):
    k=kitchen(initial(MAP,5));a=Instant(n,k)
    print(n)
    for q,act,hand,pot in [(43,5,1,(23,23)),(40,2,3,(23,23)),(46,1,3,(23,23)),(81,1,3,(23,23)),(153,1,3,(23,23)),(189,2,3,(23,23)),(126,5,3,(23,23)),(209,0,9,(23,0)),(209,3,9,(23,0))]:
        def rank(h,it):
            agg=[]
            for p in k.moves:
                if p//4==q//4:continue
                row=a.probabilities((p,q,h,hand,pot,it),60,1)
                val=row[act]-(row[act-1]if act else 0)
                agg.append((val,p))
            return sorted(agg,reverse=True)
        def m(r):return (round(r[0],4),r[1])
        print(q,act,'free',list(map(m,rank(1,())[:4])),'plate',m(rank(5,())[0]),'onion',m(rank(3,())[0]))
        spots=[]
        for x in k.counters:
            if q==209:
                r=rank(1,((x,3),))
            else:r=rank(1,((x,5),))
            spots.append((*r[0],x))
        print('placed',[(m(a),a[2])for a in sorted(spots,reverse=True)[:3]])
        a.cache.clear()
if __name__=='__main__':
    for n in sys.argv[1:]:search(n)

