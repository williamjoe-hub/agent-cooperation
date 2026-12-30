"""Create an independent simultaneous-action objective, sharing low-level trainer plumbing."""
from pathlib import Path
P=Path(__file__).parent
def read(n):return (P/n).read_text('utf8')
def save(n,s):(P/n).write_text(s,encoding='utf8')
def original(n):return read('wheel'+n).replace('wheel','sextant')
def replace(s,a,b,t):return s[:s.index(a)]+t+s[s.index(b,s.index(a)):]
for q in ('gpu30.py','check30.py','verify30.py'):
    save('sextant'+q,original(q))
save('sextantboard30.py','''from pierboard30 import layout
import mingle30 as mix
def board(spec):
    k,objects,geo=layout(spec)
    return k,objects,mix.local(k,geo)
''')
s=original('host30.cpp')
s=replace(s,'        int code=sextant::best','    }\n};','''        float p[6],v[6];sextant::prices(y,h,v,p);
        int code=0;for(int j=1;j<6;j++)if(v[j]>v[code])code=j;
        if(fixed>=3&&fixed%3==0){
            v[code]=-99.f;for(int j=0;j<6;j++)if(v[j]>v[code])code=j;
        }
        *motion=code;return code;
''')
save('sextanthost30.cpp',s)
s=original('roll30.cu')
s=replace(s,'        for(int r=0;r<5;r++)if(int(h[8+r])','    if(trace){','''        best=h[a]>-40.f?a:-1;
    }else{
        float rate[6],p[6];sextant::prices(y,h,rate,p);
        b=peer[i];critic=y[16];
        best=0;for(int j=1;j<6;j++)if(rate[j]>rate[best])best=j;
        if(!greedy){
            float high=eta*rate[best],total=0.f,ps[6];
            for(int r=0;r<6;r++){ps[r]=expf(eta*rate[r]-high);total+=ps[r];}
            float draw=fminf(.9999999f,uniforms[2*i])*total;
            int k=0;while(k<5&&draw>=ps[k]){draw-=ps[k];++k;}
            best=k;prob=ps[k]/total;
        }
        a=best;
    }
''')
s=replace(s,'    int direction=cur.past','    int selfEvent=','''    int motion=b;
''')
s=s.replace('row[13]=z.stagnant>=3;row[14]=z.p[0]/4==s/4;row[15]=u==9;', '''row[13]=demo?0.f:y[17+b];row[14]=z.p[0]/4==s/4;row[15]=u==9;''')
save('sextantroll30.cu',s)
s=original('grad30.cu')
s=replace(s,'    float score[5]', '    if(metrics){','''    float score[6],belief[6],top=-1.e10f,total=0.f,entropy=0.f;
    sextant::prices(y,h,score,belief);
    int best=0;
    for(int j=0;j<6;j++){score[j]*=eta;top=fmaxf(score[j],top);if(score[j]>score[best])best=j;}
    for(int j=0;j<6;j++)total+=expf(score[j]-top);
    float norm=top+logf(total);
    for(int j=0;j<6;j++)entropy-=expf(score[j]-norm)*(score[j]-norm);
    float lp=score[action]-norm,ratio=expf(lp)/fmaxf(1.e-8f,z[1]);
    float adv=z[3],obj=z[1]<0.f?adv:((ratio>1.f+ppo&&adv>0.f)||(ratio<1.f-ppo&&adv<0.f))?0.f:adv*ratio;
    // Forecast is fit by a proper scoring rule, never by encouraging the actor to
    // hallucinate easy teammates. Stop its gradient in the actor expectation.
    int peer=int(z[2]);
    for(int j=0;j<6;j++){
        float p=expf(score[j]-norm);
        d[j]=eta*(obj*(p-(j==action))+ent*p*(score[j]-norm+entropy))/n;
        for(int b=0;b<6;b++)d[28+6*b+j]=.82f*belief[b]*d[j];
        d[6+j]=aux*(belief[j]-(peer==j))/n;
    }
    float err=y[16]-z[4];
    d[16]=coeff*fminf(1.f,fmaxf(-1.f,err))/n;
    d[17+peer]=coeff*.77f*fminf(1.f,fmaxf(-1.f,y[17+peer]+err))/n;
    // Predict four coarse time bins for the next food hand-in.
    float peak=-1.e8f,den=0.f;
    for(int k=0;k<4;k++)peak=fmaxf(peak,y[12+k]);
    for(int k=0;k<4;k++)den+=expf(y[12+k]-peak);
    for(int k=0;k<4;k++)d[12+k]=aux*.45f*(expf(y[12+k]-peak)/den-(int(z[7])/2==k))/n;
    int ev=int(z[5]);int label=ev==0||ev==6?0:ev==1?1:ev==2?2:ev==3||ev==4?3:4;
    peak=-1.e8f;den=0.f;
    for(int k=0;k<5;k++)peak=fmaxf(peak,y[23+k]);
    for(int k=0;k<5;k++)den+=expf(y[23+k]-peak);
    for(int k=0;k<5;k++)d[23+k]=aux*.51f*(expf(y[23+k]-peak)/den-(label==k))/n;
''')
save('sextantgrad30.cu',s)
s=original('score30.py')
save('sextantscore30.py',s+read('odysseyscore30.py').split('    return dll',1)[-1])
s=original('train30.py')
s=s.replace('cfg.families=[1]','cfg.families=list(cfg.families)').replace('[1,4,6] if cfg.public','[m for m,fam in [(5,0),(7,2),(9,4)] if fam in cfg.families] if cfg.public')
s=s.replace("f'sextant_{m}.npz'", "f'board{m}_934725.npz'").replace('288 if m==6 else 1','760')
s=s.replace('assert max(map(len,self.paths.values()))<=48','assert max(map(len,self.paths.values()))<=96').replace('48+','96+').replace('bank[48:]','bank[96:]')
s=s.replace('(m>=10 or m==6)and not check','not check')
s=s.replace('adv=running-val[k]','''adv=running-val[k]
        # The partner samples simultaneously. Its actual action is an independent
        # control variate for this decision, conditional on the pre-action state.
        if not teacher:adv-=.62*np.clip(4.*out[k,:,13],-.17,.17)''')
s=s.replace("q.add_argument('--extra'", "q.add_argument('--families',nargs='+',type=int,default=[2,4,0])\n    q.add_argument('--extra'")
s=s.replace('n=144,bc=420,steps=12000,save=400,lr=.00032,bclr=.00086,ent=.021,shape=.85,eta=1.04,branch=3,span=50,copies=4,aux=.08,lam=.963','n=132,bc=480,steps=11200,save=400,lr=.00030,bclr=.00082,ent=.024,shape=.82,eta=1.04,branch=3,span=40,copies=4,aux=.112,lam=.956')
s=s.replace("q.add_argument('--student',type=float,default=.105)","q.add_argument('--student',type=float,default=.118)")
s=s.replace("'sextantgeo30.py'","'pierroute30.py'")
s=s.replace('ridertrain','sextanttrain')
s=s.replace('            keys,self.slots[m]=generate_sets(sub)',"            if m==5:\n                # Only hard trajectories are available for the open layout\n                from wharffit30 import roster\n                bucket=roster(m,'pure')*2+roster(m,'mid')\n                keys=list(dict.fromkeys(bucket))\n                self.slots[m]=np.asarray([keys.index(x)for x in bucket],'i')\n            else:\n                keys,self.slots[m]=generate_sets(sub)")
save('sextanttrain30.py',s)
s=original('fleet30.py').replace('import argparse,sextantscore30 as sextant','import argparse,sextantscore30 as sextant')
save('sextantfleet30.py',s)

