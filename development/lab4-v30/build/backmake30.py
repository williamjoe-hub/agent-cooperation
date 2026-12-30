"""Specialize the GPU trainer with exact roll-ins and whole-episode counterfactuals."""
from pathlib import Path
p=Path(__file__).resolve().parent
def rep(s,a,b):
    assert s.count(a)==1,(s.count(a),a)
    return s.replace(a,b)
k=(p/'orderedroll30.cu').read_text()
k=rep(k,'void pier_start(Lane* lanes,Episode*e,int n,int*info)','void pier_start(Lane* lanes,Episode*e,int n,int*info,const int*g,const unsigned char*plays,int cut)')
k=rep(k,'    lanes[i].z=z;lanes[i].past.begin(nullptr,z);','''    // Only actions before the intervention instant are consumed.
    // Both players' observable transitions are reproduced, including all carried items.
    lanes[i].past.begin(nullptr,z);
    for(int t=0;t<cut;t++){
        int code=plays[t*n+i];int a=code%8,b=code/8;
        z.macro=-1;int u,v,r,h;lanes[i].past.watch(g,z);
        int q=z.p[1],old=z.h[1];
        z.tick(g,a,b,u,v,r,h);
        lanes[i].past.finish(g,z,q,old);
    }
    z.macro=-1;lanes[i].z=z;''')
(p/'backroll30.cu').write_text(k)
s=(p/'fasttransitgpu30.py').read_text().replace('orderedroll30.cu','backroll30.cu')
s=rep(s,'teacher=None,debug=False):','teacher=None,debug=False,cut=0,prefix=None,match=None,fork=False):')
s=rep(s,'        self.episode.set(config)','''        assert 0<=cut<400 and span==0 and teacher is None
        turns=400-cut
        if cut:
            self.demo.set(np.ascontiguousarray(prefix[:cut],dtype='u1'))
        self.episode.set(config)''')
s=rep(s,'        continuation=[]','''        if match is not None:
            assert match.shape==(400,n)
            noise[:,:,1]=match
        noise=noise[cut:].copy()
        if fork:
            assert copies>1 and greedy==2
            noise[0,:,0]=-1.-np.arange(n,dtype='f')%copies
        continuation=[]''')
s=rep(s,'self.episode,n,self.info,block=128)','self.episode,n,self.info,self.geo,self.demo,cut,block=128)')
s=rep(s,'            for t in range(400):','            for t in range(turns):')
s=rep(s,'if not (greedy or debug or span or teacher is not None):','if not (greedy or debug or span or teacher is not None) and cut==21:')
s=rep(s,'self.rec.get(np.empty((400,n,16)','self.rec.get(np.empty((turns,n,16)')
s=rep(s,'self.trace.get(np.empty((400,n,12)','self.trace.get(np.empty((turns,n,12)')
s=rep(s,'self.fast and greedy!=1','self.fast and greedy==0')
(p/'backgpu30.py').write_text(s)

