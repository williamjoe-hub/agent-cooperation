"""Speed and behavioral equivalence audit on paired rollouts across different initial states."""
from fasttransitgpu30 import *
from wharffit30 import roster
def main(m,n):
    budget(4850)
    k,board,geo=layout(public()[m])
    names=roster(m,'pure')
    from transitscore30 import host
    dll=host()
    tr.file=locate
    starts=tr.setup(dll,m,names)
    p=model_read(HOME/'nets/wagonpilot/net3.npz')
    net=Trainer(n,4096,p)
    net.geo.set(road.encode(k,mix.local(k,geo)))
    net.peers.set(np.stack([encode_net(locate(m,u),board)for u in names]))
    def sim(j,on):
        net.recorder.enabled=on
        z=config(n,starts,names,np.random.default_rng(23+j),3,.90,1.15)
        start=time.perf_counter()
        a=net.rollout(z,98723+3*j,greedy=False,copies=3)
        return a,time.perf_counter()-start
    print('before',gpu.memory(),flush=True)
    sim(314,True);sim(431,True)
    print('captured',gpu.memory(),flush=True)
    times=[];changes=0;nwords=0
    for j in range(10):
        a,d0=sim(j,False)
        b,d1=sim(j,True)
        nums=(a[:,:,[0,4,5,6,7,8,9]]!=b[:,:,[0,4,5,6,7,8,9]]).any((0,2)).sum()
        changes+=nums;nwords+=n
        print(j,round(d0,4),round(d1,4),'changed',int(nums),'scores',int(a[:,:,4].sum()),int(b[:,:,4].sum()),flush=True)
        times.append([d0,d1])
    assert changes<.01*nwords
    free=gpu.memory();print('launches',net.recorder.runs,'equal',nwords-changes,'of',nwords,'median time',np.median(times,axis=0),'gpu',free)
    net.close()
if __name__=='__main__':main(9,144)
