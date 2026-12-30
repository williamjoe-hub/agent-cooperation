from archway_stats import *
def view():
    raw=Counter(); blocked=Counter(); jams=Counter(); spans=defaultdict(list)
    for key,g,h in load():
        ds,name,i,j=key
        c=cat(name)
        pp=h[:,0]//4;qq=h[:,1]//4
        for ep,q in enumerate(qq):
            if h[ep,12] or h[ep,13]:
                blocked[pp[ep],q,h[ep,2],h[ep,3]]+=1
        for a,b in chain(h[:,15]):
            q=qq[a]
            if b-a<8 or q in (10,11,19,16):continue
            hold=h[a,3]
            cont=(abs(pp[a:b]-q)==1)|(abs(pp[a:b]-q)==9)
            if cont.sum()<3:continue
            u=Counter(pp[a:b][cont]).most_common(1)[0]
            if h[a,2]==5 and min(h[a,4:6])<=20 and b-a<=20:continue
            jams[q,hold,u[0],h[a,2]]+=b-a
            spans[q].append((int(b-a),key,a,b,u,h[a,2:6].tolist()))
    print('total',len(blocked),sum(blocked.values()))
    for p,n in blocked.most_common(24):print('blocked',tuple(map(int,p)),n)
    for p,n in jams.most_common(25):print('jam',tuple(map(int,p)),n)
    for q in (13,22,31,40,47,48,49,50,51,52,15,33,34):
        for ex in sorted(spans[q],reverse=True)[:3]:print(q,ex)
if __name__=='__main__':view()
