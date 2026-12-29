from compare import *
def scan(tr,i):
    out=Counter()
    wait=dry=lag=still=0
    queued={}
    for t,(a,b) in enumerate(zip(tr,tr[1:])):
        u,v,ts,it=a[2+i],a[3-i],a[4],a[5]
        inv=b[2+i];peer=b[3-i];later=b[4]
        stop=a[i]//4==b[i]//4 and inv==u
        ally=a[1-i]//4==b[1-i]//4 and v==peer
        still=still+1 if ally else 0
        raw=[x for x in ts if x>20]
        hot=[x for x in ts if x<=20]
        cnt=sum(t-20 for t in raw)
        step=any(f>20 and g<f or f<=20 and g==23 for f,g in zip(ts,later))or a[8]
        dry=dry+1 if not step else 0
        lag=lag+1 if inv==u else 0
        wait=wait+1 if 0 in ts else 0
        if wait>=7 and u not in (5,9) and v not in (5,9):out['cold']+=1
        if wait>=12:out['ready']+=1
        if u==5 and v==5 and len(hot)<=1:out['dupe']+=1
        if u==5 and not hot:out['dish']+=1
        if u==3 and not raw:out['veg']+=1
        if lag>=18 and u in (1,3,9):out['same']+=1
        if still>=10:out['idle']+=1
        if v==3 and u==3 and cnt==1:out['over']+=1
        if stop:out['pause']+=1
        if stop and (u not in (1,5) or min(ts)>20):out['bad']+=1
        if dry>=30:out['slow']+=1
        if u==3 and inv==1 and not step:
            out['put']+=1
            for c,w in b[5]:
                if (c,w)not in a[5] and w==3:queued[c]=t
        if peer==3 and v==1:
            for c,w in a[5]:
                if w==3 and (c,w)not in b[5] and c in queued:
                    out['recv']+=1
                    queued.pop(c)
        if u==1 and inv==3:
            for c,w in a[5]:
                if w==3 and (c,w)not in b[5] and c in queued:
                    out['take']+=1
                    queued.pop(c)
        if t>365 and min(ts)==0 and 5 not in (u,v):out['end']+=1
    return out
def table(js,pool,variant):
    fields='cold ready dupe dish veg same idle over pause bad slow put recv take end'.split()
    print('    j    v   '+' '.join(f'{key:>5s}'for key in fields))
    for j in ranges(js):
        d=load(j,partner(j,pool),2,variant)
        if not d:continue
        arr=[scan(tr,w//2)for w,tr in enumerate(d['traces'])]
        n=len(arr)
        print(f'{j:5d} {sum(d["scores"])/n:5.2f}  '+' '.join(f'{sum(r[key]for r in arr)/n:5.1f}'for key in fields))
if __name__=='__main__':table(*sys.argv[1:4])
