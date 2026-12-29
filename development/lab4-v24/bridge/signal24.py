"""Offline sensitivity of locally trained teammates to offered resources."""
from bench24 import *
def predict(name,states,role,k):
    a=panel(name)
    if not hasattr(a,'cfg'):
        import neural_partner as p
        x=np.asarray([p.feature(k,z,role,t)for z,t in states],'f')
        return p.softmax(p.forward(x,a.weights)[-1]/a.temperature)
    import partner6 as p
    x,q=map(np.asarray,zip(*(p.encode_menu(k,z,role,t,a.cfg['nav'])for z,t in states)))
    logits=p.forward(x.astype('f'),a.w)[-1]
    prob=p.distribution(logits,q,a.cfg['temperature'])
    return np.array([(prob*(q==j)).sum(1)for j in range(6)]).T
def response(data,carrying=3):
    peer=data['peer'];k=kitchen(initial(data['map'],0));d=k.dist;D=k.link
    series=[]
    for r,trace in zip(data['runs'],data['traces']):
        if not r['left']:continue
        i=r['role'];role=1-i
        held=0;states=[];ideal=[];seq=[]
        for t,x in enumerate(trace):
            z=tuple(x[:4])+(tuple(x[4]),tuple(map(tuple,x[5])))
            s,q,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
            if v!=carrying:held=0;continue
            held+=1
            if held<10 or held%4:continue
            valid=[p for p,u in zip(k.pots,ts)if u>20]if carrying==3 else [p for p,u in zip(k.pots,ts)if u==0]
            if carrying==9:valid=k.goals
            if not valid:continue
            best=min(valid,key=lambda p:d[p][q])
            good=np.array([a==k.first[best][q] or d[best][k.moves[q][a]]<d[best][q]for a in range(6)])
            a=min(k.bridge,key=lambda c:d[c][q]);b=min(k.bridge,key=lambda c:D[c,best]);c=max(k.bridge,key=lambda c:d[c][q])
            choices=[(h,items),(1,()),(3,()),(5,()),(1,((a,3),)),(1,((b,3),)),(1,((c,3),)),(3,((a,3),)),(3,((b,3),)),(3,((c,3),)),(1,((a,5),)),(1,((b,5),)),(1,((c,5),)),(5,((b,3),))]
            for hand,slots in choices:
                temp=list(z);temp[i+2]=hand;temp[5]=slots;states.append((tuple(temp),t));ideal.append(good)
        if not states:continue
        prob=predict(peer,states,role,k)
        goal=(prob*np.array(ideal)).sum(1).reshape(-1,len(choices))
        series.extend(goal)
    if not series:return
    print(data['m'],peer,len(series),np.round(np.mean(series,axis=0)*100).astype('i').tolist(),flush=True)
if __name__=='__main__':
    for file in sorted((D/'cache').glob("h*.json.gz")):
        data=json.load(gzip.open(file,"rt"))
        if data['peer'] in rules:continue
        response(data,int(sys.argv[1]))

