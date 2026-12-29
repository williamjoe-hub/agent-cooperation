from probe import *
from collections import Counter
def trace(family,g,name,i,j,mode='base',offset=140000):
    spec=generate(family,g)
    print('\n'.join(spec['grid']))
    base=load();mate=peer(name)
    seed=offset+g*1000+j
    base.reset([seed+201+i],i)
    mate.reset([seed+202-i],1-i)
    ob=initial(spec,seed)
    if j%2:ob['players'].reverse()
    k=kitchen(ob);z=encode(k,ob)
    import generated as gen
    gen.setup(mode)
    print('pos0,pos1,h0,h1,pots action0|1  style error, active, special')
    last=-9; cnt=Counter()
    for t in range(400):
        ac=base.act_batch([ob])[0]
        bc=mate.act_batch([ob])[0]
        if i:ac,bc=bc,ac
        nxt,r=step(k,z,ac,bc)
        a=base.sessions[0];resp=a.response;alt=resp.generic
        if t<20 or z[2:4]!=nxt[2:4] or t-last>30:
            print(t,[(p//4%k.w,p//4//k.w,p%4) for p in z[:2]],z[2:],ac,bc,alt.mode,round(alt.error,2),int(a.active),int(resp.special))
            last=t
        cnt[(z,ac,bc)]+=1
        z=nxt
        ob=decode(k,z,t+1)
    print(cnt.most_common(4))
if __name__=='__main__':trace('multiroom',86200,'team',0,0,*sys.argv[1:])
