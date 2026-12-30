"""Produce CUDA and C++ adapter sources for the augmented local history policy."""
from pathlib import Path
ROOT=Path(__file__).parent
def derive(src,out,patches):
    raw=(ROOT/src).read_text('utf8')
    for before,after in patches:
        assert before in raw,before
        raw=raw.replace(before,after)
    (ROOT/out).write_text(raw,'utf8')
derive('straithost30.cpp','wakehost30.cpp',[
    ('#include "strait30.h"','#include "strait30.h"\n#include "wake30.h"'),
    ('1088','1408'),('[128]','[192]'),('j<128','j<192'),('k<128','k<192'),('[64]','[96]'),('j<64','j<96'),('k<64','k<96'),('144','192'),
    ('int count=0,miss=', 'wake::Memory past{};past.begin(g,z);\n        int count=0,miss='),
    ('for(int t=0;t<400;t++){\n            int n=', 'wake::Memory past{};past.begin(g,z);\n        for(int t=0;t<400;t++){\n            int n='),
    ('prior+1312*n,cells);','prior+1312*n,cells);past.describe(g,z,x+1408*n,cells);'),
    ('z.tick(g,action[2*n],action[2*n+1],u,v,r,h);', 'past.watch(g,z);int q=z.p[1],old=z.h[1];z.tick(g,action[2*n],action[2*n+1],u,v,r,h);past.finish(g,z,q,old);'),
    ('strait::describe(g,z,x,h,cells);','strait::describe(g,z,x,h,cells);past.describe(g,z,x,cells);'),
    ('z.tick(g,a,r,fed,plated,sold,hit);','past.watch(g,z);int q=z.p[1],old=z.h[1];z.tick(g,a,r,fed,plated,sold,hit);past.finish(g,z,q,old);')])
derive('regattaroll30.cu','wakeroll30.cu',[
    ('NC=144','NC=192'),('struct Lane{Scene z;','struct Lane{Scene z;wake::Memory past;'),
    ('lanes[i].z=z;', 'lanes[i].z=z;lanes[i].past.begin(nullptr,z);'),
    ('if(branch&&i%copies)cur.z=lanes[i-i%copies].z;','if(branch&&i%copies){cur.z=lanes[i-i%copies].z;cur.past=lanes[i-i%copies].past;}'),
    ('if(!strait::pending(g,cur.z))strait::describe(g,cur.z,features+i*strait::F,prior+i*strait::NS,cur.dest);',
     '''if(!strait::pending(g,cur.z)){
        float*x=features+i*wake::DIM;
        strait::describe(g,cur.z,x,prior+i*strait::NS,cur.dest);
        cur.past.describe(g,cur.z,x,cur.dest);
    }'''),
    ('z.tick(g,a,b,f,k,s,j);','cur.past.watch(g,z); z.tick(g,a,b,f,k,s,j);\n    int target=cur.past.finish(g,z,pos,original);'),
    ('row[15]=z.h[0]==9;', 'row[15]=target;')])
derive('regattagrad30.cu','wakegrad30.cu',[
    ('1088','1408'),('144','192'),('int n,int d){\n    int id=','int n,int d,int linear){\n    int id='),('out[id]=d==192?v:', 'out[id]=linear?v:'),
    ('d[31]=0;', '''d[31]=0;
    // Predict specific targets, their delay and the following event. All these
    // labels affect gradients only; no realized future is used as an input.
    if(z[7]<0.f){
        int key=int(-z[7]-1.f);
        int start=144;
        for(int j=0;j<4;j++){
            int count=j==0||j==2?13:j==1?7:6;
            int label=key%count;key/=count;
            float a=-1.e8f;
            for(int k=0;k<count;k++)a=fmaxf(a,y[k+start]);
            float total=0;
            for(int k=0;k<count;k++)total+=expf(y[k+start]-a);
            float coeff0=aux*(j==0?1.18f:j==1?.47f:j==2?.72f:.40f);
            for(int k=0;k<count;k++)d[k+start]=coeff0*(expf(y[k+start]-a)/total-(k==label))/n;
            start+=count;
        }
    }''')])
derive('regattagpu30.py','wakegpu30.py',[
    ("'regattaroll30.cu','regattagrad30.cu'", "'wake30.h','wakeroll30.cu','wakegrad30.cu'"),
    ('1088','1408'),('(1408,128)','(1408,192)'),('(128,)','(192,)'),('(128,64)','(192,96)'),('(64,)','(96,)'),('(64,144)','(96,192)'),
    ('(144,)','(192,)'),('(1408,128,64,144)','(1408,192,96,192)'),('(n,144)','(n,192)'),
    ('(128,64,144)','(192,96,192)'),('v[2*i+1],n,d,block=256','v[2*i+1],n,d,int(i==2),block=256'),('mem(256*n)','mem(1024*n)'),('info[0]<1024','info[0]<4096')])
derive('regattatrain30.py','waketrain30.py',[
    ('from regattagpu30','from wakegpu30'),
    ("'regattatrain30.py','regattagpu30.py','regattaroll30.cu','regattagrad30.cu'", "'waketrain30.py','wakegpu30.py','wakeroll30.cu','wakegrad30.cu','wake30.h','makewake30.py'"),
    ('''        if len(w['A'])==1088:return model_read(path)
        assert len(w['A'])==896 and w['c'].shape==(96,)
        p=model_split(model_init(cfg.seed))
        p['A'][896:]*=.018
        p['A'][:896]=w['A'];p['C'][:,:96]=w['C'];p['c'][:96]=w['c']
        p['C'][:,96:]=0.
        for k in 'aBb':p[k]=w[k].copy()''',
     '''        if len(w['A'])==1408:return model_read(path)
        assert len(w['A']) in (896,1088)
        p=model_split(model_init(cfg.seed))
        # Retain the old computation path at initialization. Additional
        # neurons can immediately respond to spatial and memory features.
        for k in 'AaBbCc':
            if k=='A':p[k][:,:128]=0.
            elif k=='B':p[k][:,:64]=0.
            elif k=='C':p[k][:,:144]=0.
            p[k][tuple(slice(j)for j in w[k].shape)]=w[k]'''),
    ('    use=out[:,:,0]>=0','''    nxt=np.full(n,12,'i');second=nxt.copy();lag=np.full(n,100,'i')
    labels=np.empty((t,n),'i')
    horizon=np.minimum(t,np.arange(t)+38)
    feeds=np.r_[np.zeros((1,n),'i'),np.cumsum(out[:,:,5],0,dtype='i')]
    forecast=np.minimum(5,feeds[horizon]-feeds[:-1])
    first_id=out[:,:,15].astype('i')
    for k in range(t-1,-1,-1):
        hit=first_id[k]>=0
        lag=np.where(hit,1,lag+1)
        second=np.where(hit,nxt,second)
        nxt=np.where(hit,first_id[k],nxt)
        group=(lag>1).astype('i')+(lag>3)+(lag>5)+(lag>8)+(lag>13)+(lag>24)
        labels[k]=np.where(lag>32,12,nxt)+13*(group+7*(second+13*forecast[k]))
    y[:,:,7]=-1.-labels
    use=out[:,:,0]>=0''')])
derive('straitscore30.py','wakescore30.py',[('straitgpu30','wakegpu30'),('straithost30','wakehost30'),("'strait'","'wake'") ] if "'strait'" in (ROOT/'straitscore30.py').read_text()else [('straitgpu30','wakegpu30'),('straithost30','wakehost30')])
derive('straitcheck30.py','wakecheck30.py',[('straitscore30','wakescore30'),('from strait30','from wake30'),('1088','1408')])
derive('straitverify30.py','wakeverify30.py',[('straitscore30','wakescore30'),('net.geo.set(geo)','net.geo.set(mix.local(k,geo))'),("if __name__=='__main__':verify(", "if __name__=='__main__':budget(int(sys.argv[5]));verify(")])

