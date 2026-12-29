from drive import *
def roll(name,tag,mode,j,t):
    tr=source(name,tag,mode)[1][j]
    k=kitchen(initial(MAP,5));agent=Instant(name,k)
    a,b,h,g,p,it=restore(tr[t],0)
    print(name,j,t,a,b,h,g,p,it)
    for pose in [135,132,133,96,205,210,124,127,46,76,79]:
        z=pose,b,h,g,p,it
        seen=[];history=Counter()
        rng=np.random.default_rng(415)
        for m in range(48):
            v=agent.act(z,t+m,1,rng.random());history[z[1]//4]+=1
            z,n=step(k,z,4,v)
            if not seen or seen[-1]!=z[1]//4:seen.append(z[1]//4)
        print(pose,seen[:13],history.most_common(4))
if __name__=='__main__':
    for spec in sys.argv[1:]:
        a,j,t=spec.split(',')
        roll(a,'foundation','base',int(j),int(t))

