"""Matched policy improvements with branch end values measured before reset."""
from junctiongpu30 import *
class Bloom(Trainer):
    def rollout(self,config,seed,greedy=False,eta=1.,shape=.7,span=0,copies=1,teacher=None,debug=False):
        n=self.n;assert n==len(config)and config.dtype==np.int32 and n%copies==0
        self.episode.set(config)
        rng=np.random.default_rng(seed)
        noise=rng.random((400,n,2),dtype='f')
        if copies>1:
            assert span and 400%span==0 and teacher is None and not greedy
            # Stratify the initial plan choice. Later draws match for both players:
            # identical decisions now have identical payoffs, even in long forks.
            noise.reshape(400,n//copies,copies,2)[:]=noise[:,::copies,None,:].copy()
            offsets=np.arange(copies,dtype='f')/copies
            a=noise[::span,:,0].reshape(400//span,n//copies,copies)
            a[:]=(a+offsets)%1.
        continuation=[]
        self.uniform.set(noise)
        if teacher is not None:self.demo.set(teacher)
        self.pier_start(n,self.lanes,self.episode,n,self.info,block=128)
        for t in range(400):
            x=self.feed.offset(t*n*896*4);h=self.hints.offset(t*n*1040*4);rec=self.rec.offset(t*n*16*4)
            u=self.uniform.offset(t*n*8)
            if span and t and t%span==0:
                # Read all branch end values before any lane is reset. Only macro
                # identifiers are cleared, as also required for the next window.
                self.pier_input(n,self.geo,self.lanes,x,h,n,t,0,1,1,block=32)
                estimate=self.forward(x,self.slow,n,True)
                continuation.append(estimate.get(np.empty((n,96),'f'))[:,16].copy())
            self.pier_input(n,self.geo,self.lanes,x,h,n,t,span,copies,int(teacher is not None),block=32)
            if teacher is None:
                self.pier_peer(n*96,self.geo,self.lanes,self.episode,self.peers,u,self.enemy,n,block=96)
                y=self.forward(x,self.slow if greedy else self.current,n,self.fast and not greedy)
            else:y=self.act[-1]
            self.pier_advance(n,self.geo,self.lanes,y,h,self.enemy,u,rec,n,int(greedy),
                    self.demo.offset(t*n*4)if teacher is not None else gpu.P(),float(eta),float(shape),
                    self.trace.offset(t*n*12*4)if debug else gpu.P(),block=64)
        results=self.rec.get(np.empty((400,n,16),'f'))
        info=self.info.get(np.empty(3,'i'))
        assert info[0]<1024 and info[2]==24,info
        if continuation:
            results[span-1:-1:span,:,11]=np.asarray(continuation)
        if debug:return results,self.trace.get(np.empty((400,n,12),'i')),noise
        return results
