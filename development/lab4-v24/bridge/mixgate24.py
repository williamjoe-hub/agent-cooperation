from traceppo24 import *
def rows(g):
    keys=lambda r:(r['peer'],r['role']*6+r['idx'])
    if not g.startswith('ppo'):
        p=D/f'proberobust2-{g}.json'
        if not p.exists():p=D/f'audit-stove24-{g}.json'
        alpha={keys(r):r['new']for r in read(p)['rows']}
        safe={keys(r):r['new']for r in read(D/f'audit-stove_safe24-{g}.json')['rows']}
    out=[]
    for _,peer,d in samples(0,[g]):
        if g.startswith('ppo'):
            alpha={(peer,i):r['score']for i,r in enumerate(duel(peer,None,'alpha')['runs'])}
            safe={(peer,i):r['score']for i,r in enumerate(duel(peer,None,'safe')['runs'])}
        for j,r in enumerate(d['runs']):
            start=r['active'];t=max(start,10)
            if t>200:continue
            l=d['traces'][j][t];ts=l[4];idx=r['role']
            a=alpha[peer,j];s=safe[peer,j]
            out.append(dict(a=a,s=s,b=r['score'],left=r['left'],t=t,start=start,eff=ts[0]+t,pot=ts[0],v=l[3-idx],peer=peer,idx=j,g=g))
    return out
if __name__=='__main__':
    data=[]
    for g in ('ppo0','ppo1','ppo2','dev','val','cold','pg','pgval','fixed','rules','unseen'):
        x=rows(g);data+=x
        methods=[]
        for lo,latest in [(0,1000),(400,0),(9,1000),(9,28),(9,29),(13,28),(10,28),(15,1000),(18,1000),(0,28)]:
            methods.append(sum((r['a']if r['start']>=lo and r['eff']<=latest else r['s'])-r['b']for r in x))
        print(g,len(x),methods)
    save(D/'mixgate.json',data)

