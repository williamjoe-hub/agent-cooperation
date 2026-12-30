from pathlib import Path
P=Path(__file__).parent
def src(f):return (P/f).read_text('utf8')
def write(f,x):(P/f).write_text(x,'utf8')
def edit(x,a,b,k=1):
    assert x.count(a)==k,(a,x.count(a))
    return x.replace(a,b)
x=src('junction30.cu')
x=x.replace('int NC=96','int NC=160')
x=edit(x,'struct Lane{Scene z;int dest[16];};','struct Lane{Scene z;int dest[16];int birth[7],from;};')
x=edit(x,'    lanes[i].z=z;', '''    lanes[i].z=z;
    for(int k=0;k<7;k++)lanes[i].birth[k]=-1;
    lanes[i].from=-1;''')
x=edit(x,'if(branch||imitate)cur.z.macro=-1;', '''if(branch||imitate){
        cur.z.macro=-1;
        // Credit is confined to a single uninterrupted interval.
        for(int k=0;k<7;k++)cur.birth[k]=-1;
        cur.from=-1;
    }''')
x=edit(x,'    z.tick(g,a,b,f,k,s,j);','''    int my=z.h[0],own=z.p[0];
    z.tick(g,a,b,f,k,s,j);''')
x=edit(x,'    row[15]=z.h[0]==9;', '''    row[12]=7.f;row[13]=7.f;row[15]=-1.f;
    // Track actual item lineage, not changes in aggregate shelf occupancy.
    // The first-arriving player acts first in the simulator's role order.
    for(int actor=0;actor<2;actor++){
        bool mate=actor!=z.role;
        int prev=mate?original:my,now=z.h[int(mate)];
        if(prev==now)continue;
        int c=cell(g,mate?pos:own);
        if(type(g,c)==6&&g[100+c]>0){
            const int slot=g[100+c]-1,what=prev==1?now:prev;
            if(mate){
                row[12]=slot;
                row[13]=(prev==1?0:3)+(what==3?0:what==5?1:2);
                cur.from=prev==1?cur.birth[slot]:-1;
                cur.birth[slot]=-1;
            }else cur.birth[slot]=prev!=1&&(prev==3||prev==5)?t:-1;
        }else if(mate){
            if((type(g,c)==3||type(g,c)==4)&&(prev==3||prev==5))
                row[15]=cur.from;
            cur.from=-1;
        }
    }''')
scene=src('portscene30.h')
if 'z.role' not in scene and 'role' not in scene:
    print([v.strip()for v in scene.splitlines()if any(k in v for k in ('turn','assign','init','self'))][:6])
    assert 'turn' in scene
    x=x.replace('actor!=z.role','actor!=z.turn')
write('banyanroll30.cu',x)
x=src('junctiongrad30.cu')
x=x.replace('d==96?v','d==160?v').replace('id*96','id*160')
x=edit(x,'    d[31]=0;', '''    d[31]=0;
    int code=int(-z[7]-1.f);
    for(int a=0;a<4;a++){
        float prob[8]; int off=96+8*a;
        banyan::simplex(y+off,prob);
        float scale0=aux*(a==0?1.16f:a==1?.73f:a==2?.48f:.84f);
        for(int k=0;k<8;k++)d[off+k]=scale0*(prob[k]-(k==(code&7)))/n;
        code>>=3;
    }
    float f[32];banyan::gate(y,f);
    for(int k=0;k<32;k++)d[128+k]=d[k%16]*f[k];''')
x+='''extern "C" __global__ void banyan_adjust(float*y,int n){
    int i=threadIdx.x+blockDim.x*blockIdx.x;
    if(i<n)banyan::apply(y+160*i);
}
'''
write('banyangrad30.cu',x)
x=src('portgpu30.py')
x=edit(x,"'junction30.cu','junctiongrad30.cu'","'banyan30.h','banyanroll30.cu','banyangrad30.cu'")
x=x.replace("'learn_gather','learn_activate'","'banyan_adjust','learn_gather','learn_activate'")
x=edit(x,'        return left','        self.banyan_adjust(n,left,n,block=128)\n        return left')
x=edit(x,'(896,128),(128,),(128,64),(64,),(64,96),(96,)','(896,192),(192,),(192,96),(96,),(96,160),(160,)')
x=x.replace('128,64,96)','192,96,160)').replace('(896,128),(128,64),(64,96)','(896,192),(192,96),(96,160)')
x=x.replace('mem(256*n)','mem(320*n)').replace('info[0]<1024','info[0]<1280')
write('banyangpu30.py',x)
x=src('porthost30.cpp').replace('#include "port30.h"','#include "port30.h"\n#include "banyan30.h"')
x=edit(x,'float A[896][128],a[128],B[128][64],b[64],C[64][96],c[96];','float A[896][192],a[192],B[192][96],b[96],C[96][160],c[160];')
x=edit(x,'float m[128],u[64],y[96];','float m[192],u[96],y[160];')
x=edit(x,'k<96;k++)y[k]+=s*C[j][k];}','k<160;k++)y[k]+=s*C[j][k];}\n        banyan::apply(y);')
x=x.replace('k<128;k++)m','k<192;k++)m').replace('j<128;j++){float s','j<192;j++){float s').replace('k<64;k++)u','k<96;k++)u').replace('j<64;j++){float s','j<96;j++){float s')
write('banyanhost30.cpp',x)
x=src('port30.py')
x=edit(x,'            logits=y[:16]+h+.22*(r@y[32:])','''            logp=y[96:128].reshape(4,8)
            p=np.exp(logp-logp.max(1,keepdims=True))
            u,v,g,s=p/p.sum(1,keepdims=True)
            signal=g[0]+g[1]+g[2]+.36*g[3]-.31*g[5]-.55*g[6]-g[7]
            f=np.full(16,s[1]+s[4]-s[0]-s[3],'f')
            f[:7]=u[:7]+.41*v[:7]-.16
            y[:16]+=f*y[128:144]+signal*y[144:]
            logits=y[:16]+h+.22*(r@y[32:96])''')
write('banyan30.py',x.replace("('port30_'+key","('banyan30_'+key"))
x=src('portboard30.py').replace('porthost30.dll','banyanhost30.dll')
write('banyanboard30.py',x)
for unit in ['portverify','portgrid','portcheck']:
    x=src(unit+'30.py').replace('portgpu30','banyangpu30').replace('portboard30','banyanboard30').replace('porthost30','banyanhost30').replace('from port30 import','from banyan30 import')
    write(unit.replace('port','banyan')+'30.py',x)


write('banyanboard30.py',src('banyanboard30.py').replace('from portgpu30 import','from banyangpu30 import'))
x=src('porttrain30.py').replace('portgpu30','banyangpu30').replace('portboard30','banyanboard30')
x=x.replace("'porttrain30.py'","'banyantrain30.py','makebanyan30.py','banyan30.h','banyanroll30.cu','banyangrad30.cu','banyanhost30.cpp'")
x=edit(x,'    return model_read(f)', '''    with np.load(f)as w:
        if len(w['c'])==160:return model_read(f)
        p=model_split(model_init(cfg.seed))
        for k in 'AaBbCc':
            if k in 'ABC':
                p[k][:,:w[k].shape[1]]=0.
                if k=='C':p[k][:,128:]=0.
            p[k][tuple(slice(i)for i in w[k].shape)]=w[k]
        return tr.joined(p.values())''')
t=src('piertrain30.py')
part=t[t.index('def targets('):t.index('def generate_sets(')]+t[t.index('def learn_batch('):t.index('def parameters(')]
part=edit(part,'    use=out[:,:,0]>=0', '''    # First and following handoff.  A missing event beyond the
    # observation horizon is a well-defined eighth category.
    seq=out[:,:,12].astype('i')
    typ=out[:,:,13].astype('i')
    grid=np.arange(t,dtype='i')[:,None]
    frame=np.minimum.accumulate(np.where(seq<7,grid,t)[::-1],axis=0)[::-1]
    lag=frame-grid
    horizon=((grid//span+1)*span if span else t)
    col=np.arange(n)[None,:]
    val=(frame<horizon)&(lag<33)
    u=np.minimum(frame,t-1)
    first=np.where(val,seq[u,col],7)
    item=np.where(val,typ[u,col],7)
    delay=np.searchsorted(np.array([0,2,4,7,11,18,32],'i'),np.where(val,lag,33))
    j=np.minimum(frame+1,t-1)
    b=frame[j,col]
    second=np.where((frame<t-1)&(b<horizon)&(b-grid<45),seq[np.minimum(b,t-1),col],7)
    y[:,:,7]=-1.-(first+8*(second+8*(delay+8*item)))
    use=out[:,:,0]>=0''')
x=x.replace('def parameters(cfg):',part+'\ndef parameters(cfg):')
x=edit(x,'        cnt,metrics=learn_batch(','''        # Move a share of the reward to the actual originating counter
        # deposit only after verifying that it was successfully consumed.
        ix,seat=np.where(out[:,:,15]>=0)
        starts=out[ix,seat,15].astype('i')
        assert np.all(starts<=ix)
        if span:assert np.all(starts//span==ix//span)
        amount=(.161*out[ix,seat,5]+.147*out[ix,seat,6])*cfg.shape*cfg.credit
        before=out[:,:,3].sum(dtype='d')
        np.add.at(out[:,:,3],(starts,seat),amount)
        out[ix,seat,3]-=amount
        assert abs(out[:,:,3].sum(dtype='d')-before)<.005
        cnt,metrics=learn_batch(''')
x=edit(x,'int(paired),float(out[:,:,7].sum(0).mean()),metrics])','int(paired),float(out[:,:,7].sum(0).mean()),metrics,len(ix),float(amount.sum())])')
x=edit(x,'public=0,augment=.5','public=0,credit=.66,augment=.5')
x=edit(x,'    def snapshot(j):','    if cfg.public:hold+=[2,8]\n    def snapshot(j):')
write('banyantrain30.py',x)


x=src('banyanboard30.py')
x=x.replace('def ready(self,m,net,r):','def ready(self,m,net,r,pick):')
x=edit(x,"            if len(self.spares)>22:self.spares.popitem(last=False)","            if len(self.spares)>22:self.spares.pop(next(q for q in self.spares if q>10))")
x=edit(x,'peer_transform(w,order,p)for w in self.spares[m]', 'peer_transform(self.spares[m][j],order,p)for j in pick')
x=edit(x,'        sides=self.ready(m,net,rot)','''        count=len(self.paths[m])
        pick=list(range(count))if det or count<=12 else rng.choice(count,12,replace=False)
        sides=self.ready(m,net,rot,pick)''')
x=edit(x,'ns=cfg.n//copies;n=len(self.paths[m])','ns=cfg.n//copies;n=len(pick)')
write('banyanboard30.py',x)

