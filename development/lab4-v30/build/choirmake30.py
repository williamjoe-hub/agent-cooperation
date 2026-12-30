"""Rebuild the primitive mixture learner from the verified simulator."""
from pathlib import Path
p=Path(__file__).resolve().parent
def cut(s,a,b,t):
    i=s.index(a);j=s.index(b,i)
    return s[:i]+t+s[j:]
def get(f):return (p/f).read_text('utf8')
def put(f,s):
    if f.endswith('.py'):compile(s,f,'exec')
    (p/f).write_text(s,encoding='utf8')
s=get('orderedroll30.cu').replace('if(branch||imitate)cur.z.macro=-1;','cur.z.macro=-1;')
s=s.replace('transit::apply(g,cur.z,x,prior+i*transit::STRIDE,cur.dest);','transit::apply(g,cur.z,x,prior+i*transit::STRIDE,cur.dest);\n        choir::context(g,cur.z,prior+i*transit::STRIDE);')
s=cut(s,'    if(strait::pending(g,z)){','    int original=',r'''    choir::Mix m;
    m.run(y,h,greedy?1.f:eta);
    int branch=(greedy==2&&uniforms[2*i]<0.f)?int(-uniforms[2*i])-1:0;
    if(greedy&&branch==0&&((z.stagnant>=3&&z.stagnant%4==3)||(z.dry>=29&&z.dry%5==0)))branch=1;
    baseMove=m.pick(0);
    a=greedy?m.pick(branch):m.select(uniforms[2*i]);
    choice=a;prob=m.p[a];
    int reversal=(a<4&&go(g,z.p[0],a)/4==z.prior[0]&&z.quiet[0]>=2);
''')
s=s.replace('reward-=.00061f*(a==4&&baseMove!=4);','reward-=.00058f*(a==4&&baseMove!=4)+.0013f*reversal;')
s=s.replace('row[12]=transit::score(y,h,choice%16);','row[12]=logf(fmaxf(1.e-9f,m.p[choice]));').replace('row[13]=strait::score(y,h,choice%16,a);','row[13]=0.f;')
put('choirroll30.cu',s)
s=get('transitgrad30.cu')
s=cut(s,'    int raw=','    for(int j=0;j<32;j++){',r'''    int move=int(z[0]);
    bool rank=z[7]>1.5f;
    choir::Mix m;m.run(y,h,rank?1.f:eta);
    int best=m.pick(0);
    float lp=logf(fmaxf(1.e-9f,m.p[move])),el=0.f;
    for(int a=0;a<6;a++)el+=m.p[a]*logf(fmaxf(1.e-9f,m.p[a]));
    float adv=z[3],ratio=m.p[move]/fmaxf(z[1],1.e-9f);
    float obj=((ratio>1.f+ppo&&adv>0.f)||(ratio<1.f-ppo&&adv<0.f))?0.f:adv*ratio;
    float g[6];
    for(int a=0;a<6;a++)g[a]=(obj*(m.p[a]-(a==move))+ent*m.p[a]*(logf(fmaxf(1.e-9f,m.p[a]))-el))/n;
    if(rank){
        int ref=int(z[1]);float prior=z[5];
        float delta=lp-logf(fmaxf(1.e-9f,m.p[ref]))-prior-adv;
        float grad=.32f*fminf(1.52f,fmaxf(-1.52f,delta))*z[6]/(n*(1.f+.113f*prior*prior));
        for(int j=0;j<6;j++)g[j]=grad*((j==move)-(j==ref));
        coeff=0.f;aux=0.f;
    }
    m.backward(g,rank?1.f:eta,d);
''')
s=s.replace('float((locked||best==sel)&&move==dir)','float(move==best)').replace('(-(locked?0.f:el)-pl)','(-el)').replace('d[272+i]=0.f;','if(i>5)d[272+i]=0.f;')
put('choirgrad30.cu',s)
s=get('fasttransitgpu30.py').replace("'orderedroll30.cu','transitgrad30.cu'","'choir30.h','choirroll30.cu','choirgrad30.cu'")
put('choirgpu30.py',s)
s=get('fasttransittrain30.py').replace('fasttransitgpu30','choirgpu30').replace('fasttransittrain30','choirtrain30')
s=s.replace("'orderedroll30.cu'","'choirmake30.py','choir30.h','choirroll30.cu','choirgrad30.cu','orderedroll30.cu'")
s=s.replace('            w=net.params()','            w=net.params()')
s=s.replace('    net=Trainer(cfg.n,cfg.mb,parameters(cfg),not cfg.fp32)', '''    seed=parameters(cfg)
    initial=model_split(seed)
    # Unused rows are newly activated as residual primitive logits.
    initial['C'][:,272:]=0.;initial['c'][272:]=0.
    net=Trainer(cfg.n,cfg.mb,seed,not cfg.fp32)''')
s=s.replace('    if not teacher:\n        v[:,3]', '    if not teacher:\n        v[:,3]')
put('choirtrain30.py',s)
s=get("transithost30.cpp").replace('#include "transit30.h"','#include "transit30.h"\n#include "choir30.h"')
s=cut(s,'        float top=-1.e8f;int sel=', '    }\n};',r'''        choir::Mix mix;mix.run(y,h,1.f);
        *motion=mix.pick(fixed);return *motion;
''')
s=cut(s,'                    int best=fn->choose','                }\n            }\n            if(view)',r'''                    choir::context(g,z,h);
                    int level=mix&&((z.stagnant>=3&&z.stagnant%4==3)||(z.dry>=29&&z.dry%5==0))?1:0;
                    fn->choose(x,h,level,&a);choices++;
''')
s+=r'''
PUBLIC int gradient30(const float *y,const float *h,const float *g,float *out,float *prob,float eta){
    choir::Mix mix;mix.run(y,h,eta);
    mix.backward(g,eta,out);memcpy(prob,mix.p,24);return mix.pick(0);
}
'''
put('choirhost30.cpp',s)
put('choirscore30.py',get('transitscore30.py').replace('transithost30','choirhost30').replace('transitgpu30','choirgpu30'))
put('choirfleet30.py',get('transitfleet30.py').replace('transitscore30','choirscore30').replace("'rafts'","'choirs'"))
put('choirTest30.py',get('transitTest30.py').replace('transit30','choir30'))
s=get('transit30.py')
s=cut(s,'    def macro(', 'def apply_trip',r'''    def macro(self,params,mix=1):
        self.option=-1
        x,h,cells,r,parts=self.features2()
        A,a,B,b,C,c=params
        y=np.tanh(np.tanh(x@A+a)@B+b)@C+c
        y[:16]+=forecast(y)@y[192:256].reshape(4,16)
        logits=h+y[:16]+.22*(r@y[32:96])+.31*(x[1408:1664].reshape(16,16)@y[256:272])
        shared=y[96:101]+.29*(x[896:1056].reshape(5,32)@y[102:134])
        score=np.zeros(6,'f')
        w=np.exp(logits-logits.max())
        for j in range(16):
            if h[j]<=-40 or w[j]<1.e-22:continue
            u=self.priorities(j,cells[j],parts)
            if isinstance(u,(int,np.integer)):score[u]+=w[j]
            else:
                d=u[:5]+shared;d=np.where(u[:5]>-40,d,-1000.)
                p=np.exp(d-d.max());score[:5]+=w[j]/p.sum()*p
        s,q=self.p
        imp=.48*y[272:278]
        for j,v in enumerate(self.k.moves[s]):
            if j<4 and self.previous[0]==v//4:
                if self.quiet[0]>1:imp[j]-=.81
                if self.dry>=22 and self.quiet[0]>2:imp[j]-=.98
            if self.blocked>=2 and v//4==q//4:imp[j]-=2.1
            if self.stagnant>=3 and v==s and j!=5:imp[j]-=.81
        if self.h[0]!=5 and self.still[0]>=4:imp[4]-=1.04
        score*=np.exp(imp-imp.max())
        best=int(score.argmax())
        if mix and (self.stagnant>=3 and self.stagnant%4==3 or self.dry>=29 and self.dry%5==0):
            peak=score.sum()*1.e-8;score[best]=-1.
            alt=int(score.argmax())
            if score[alt]>peak:best=alt
        return best

''')
put('choir30.py',s)

