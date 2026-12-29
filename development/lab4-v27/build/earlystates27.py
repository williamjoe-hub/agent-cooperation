"""Prepare public opening states from a deployed baseline and independently drawn visible teammates."""
from bench27 import *
from dynamics import encode,decode,step
def work(m,n=80,stop=26):
    dst=D27/'rail'/'opening';dst.mkdir(exist_ok=True)
    out=dst/f'm{m}.npz'
    if out.exists():return
    guard(4220)
    agent,ref=pick('base');data=[]
    spec=public()[m];r=11841221+47*m
    k=kitchen(initial(spec,r))
    for side in [0,1]:
        for g,u in enumerate(RULES):
            starts=[r+i*7351+side*21+g*132721 for i in range(n)]
            obs=[initial(spec,y)for y in starts]
            for o in obs[1::2]:o['players'].reverse()
            agent.reset([y+1+side for y in starts],side)
            mate=Local(u,m,[y+2-side for y in starts],1-side)
            z=[encode(k,o)for o in obs]
            for t in range(stop):
                own=agent.act_batch(obs);teammate=mate.act_batch(obs)
                for i,(s,a,b)in enumerate(zip(z,own,teammate)):
                    if len(s[5])<=3:
                        c=sum((x+(82 if h==5 else 164 if h==9 else 0))<<(8*j)for j,(x,h)in enumerate(s[5]))
                        key=(c<<34)|(s[side]<<25)|(s[1-side]<<16)|((s[2+side]//2)<<13)|((s[3-side]//2)<<10)|(s[4][0]<<5)|(s[4][1]if len(s[4])>1 else 23)
                        data.append((key,t,side))
                    z[i]=step(k,s,*((b,a)if side else(a,b)))[0]
                    obs[i]=decode(k,z[i],t+1)
    x=np.array(data,'u8,u4,u4')
    np.savez_compressed(out,x=x,sha=ref,n=n)
    print(m,len(x),len(np.unique(x['f0'])),flush=True)
if __name__=='__main__':
    for label in sys.argv[1:]:work(int(label))
