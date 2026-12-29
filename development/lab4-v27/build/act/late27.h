// Train with real configurations sampled from cooperative rollouts. Preserve the complete
// visible option memory, including both cooks' trip and service history, on every restart.
#include "pace_core27.h"
#include "mentors26.h"

struct Late: Pace {
    int features(const World&z,int i,int t,float*f,float*h){
        int n=Pace::features(z,i,t,f,h);
        fill(f+n,f+NIN,0.f);n=CORE_IN+416;
        auto add=[&](float value){f[n++]=value;};
        int left=400-t;
        for(int u:{3,6,9,12,15,19,23,26,29,32,36,41,46,52,60,70,80,92,107,128})add(left<=u);
        int earliest=200,nearest=200;
        auto shortway=[&](int a,int goal,int *src,int len){
            int d=110;auto cp=paths(a);
            for(int x=0;x<len;x++){
                auto p=cp[src[x]];if(p.d<90)d=min(d,p.d+paths(p.end)[goal].d);
            }
            return d;
        };
        for(int j=0;j<2;j++){
            int u=z.pose[i^j],g=z.hand[i^j],d=93;
            for(int a=0;a<npass;a++)d=min(d,(int)paths(u)[pass[a]].d);
            add(g==9&&d<=left);add(g==9&&d+3<=left);add(g==9&&d>left);
            add(g==9?clamp(left-d,-10,10)*.1f:0.f);
            add(g==9&&d+1==left);add(g==9&&d==left);
        }
        for(int p=0;p<2;p++){
            if(p>=n_pots){n+=42;continue;}
            int c=design[p],stage=z.stage[p],need=max(0,stage-20);
            int feed[2],plate[2],serve[2],round=100,dishway=100;
            for(int a=0;a<nfood;a++)round=min(round,shortway(paths(z.pose[i])[c].end,c,food+a,1));
            for(int j=0;j<2;j++){
                int s=z.pose[i^j],g=z.hand[i^j];auto r=paths(s);
                auto via=[&](int target,int *src,int count){
                    if(g==target)return (int)r[c].d;
                    int d=shortway(s,c,src,count);
                    for(int a=0;a<length;a++)if(z.stock[a]==target&&r[a].d<90)d=min(d,r[a].d+paths(r[a].end)[c].d);
                    return d+(g==1?0:6);
                };
                feed[j]=via(3,food,nfood);plate[j]=via(5,dish,ndish);
                int dst=93;
                for(int a=0;a<npass;a++)dst=min(dst,(int)paths(r[c].end)[pass[a]].d);
                serve[j]=dst;dishway=min(dst,dishway);
            }
            int gap=need?min(feed[0],feed[1])+max(0,need-1)*max(1,round/2):0;
            int ready=need?gap+21:stage+1;
            int finish=max(ready,min(plate[0],plate[1]))+dishway;
            auto slack=[&](int cost){
                int d=left-cost;add(clamp(d,-20,20)*.05f);
                for(int x:{0,2,5,10,20})add(d>=x);
            };
            slack(finish);
            for(int j=0;j<2;j++){
                slack(max(ready,plate[j])+serve[j]);
                slack(need?feed[j]+21+serve[j]:plate[j]+serve[j]);
                add(int(plate[j]<=ready));add(feed[j]<=gap);add(need&&feed[j]<feed[j^1]);
                add(feed[j]<left-21-serve[j]);add(plate[j]<=plate[j^1]);add(plate[j]<left-serve[j]);
            }
            nearest=min(nearest,finish);
            if(need)earliest=min(earliest,feed[0]+21+serve[0]);
        }
        add(nearest>left);add(earliest>left);add(nearest+16<=left);add(nearest+26<=left);
        add(earliest+8<=left);add(earliest+24<=left);add(memo.hold[1]>left);add(empty>left);
        assert(n<=NIN);
        return n;
    }
};
EXEC25(NIN,80,48,18,16,Late)
using forkmemory=Late;
#include "resume25.h"
struct Epoch27 {
    World z;
    Late memory;
    int role,mate,start;
    float temp;
};
static vector<Epoch27> starts27;
PUBLIC int sample27(int seed,int count,const int*init,const int*partner,const float*temp,const Fn*fn){
    n=1;rg.seed(seed);
    for(int j=0;j<count;j++){
        int i=j&1;
        reset24(init+2*j);
        Late m;m.initialize(all[0],i);
        int at=245+rg()%29;
        int tick=-1,pick=-1;
        bool greedy=(rg()%8)>2;
        for(int t=0;t<382;t++){
            World z=all[0];
            if(at==t){
                starts27.push_back({z,m,i,partner[j],t,temp[j]});
                at+=24+rg()%17;
            }
            int a=pick<0?-1:m.action(z,i,t,pick,t-tick);
            if(a<0){
                float x[NIN+16],h[NA];
                int used=m.features(z,i,t,x,h);
                fill(x+used,x+NIN,0.f);
                pick=fn->choose(x,h,rand25(),greedy);tick=t;
                a=m.action(z,i,t,pick,0);if(a<0)a=4;
            }
            B acts[2],r[2][NF];acts[i]=a;
            acts[i^1]=mixed26(partner[j],z,t,temp[j],i^1,rand25());
            move24(acts,r[0]);m.note(z,all[0],i,a,t+1);
            if(m.interrupt(z,all[0],i,a,t+1-tick,pick))pick=-1;
        }
    }
    return (int)starts27.size();
}
PUBLIC int suffix27(int seed,int count,int greedy,const int*ids,const Fn*fn,float*obs,float*hints,float*yout,int*counts,int*who,float*temp,int*role){
    n=1;rg.seed(seed);int used=0;
    for(int j=0;j<count;j++){
        const auto& initial=starts27[ids[j]];
        int i=initial.role,t=initial.start,begin=used,q=initial.mate;
        auto m=initial.memory;
        who[j]=q;temp[j]=initial.temp;role[j]=i;all[0]=initial.z;
        while(t<400){
            float*f=obs+used*NIN,*h=hints+used*NA,*y=yout+used*16;
            int d=m.features(all[0],i,t,f,h);
            if(d>NIN)return -d;
            fill(f+d,f+NIN,0.f);fill(y,y+16,0.f);
            int a=fn->choose(f,h,rand25(),greedy);
            y[0]=a;y[1]=t;y[2]=j;y[3]=q;
            int first=t;
            while(t<400){
                World z=all[0];int u=m.action(z,i,t,a,t-first);
                if(u<0){if(t>first)break;u=4;}
                B acts[2],r[2][NF];
                acts[i]=u;acts[1-i]=mixed26(q,z,t,temp[j],1-i,rand25());
                move24(acts,r[0]);
                t++;
                m.note(z,all[0],i,u,t);
                for(int side=0;side<2;side++){
                    auto raw=r[i^side];int start=5+4*side;
                    y[start]+=raw[2];y[start+1]+=raw[3];y[start+2]+=raw[4];y[start+3]+=raw[5];
                }
                y[13]+=r[i][7];y[14]+=r[i][8];y[15]+=r[i][6];
                if(m.interrupt(z,all[0],i,u,t-first,a))break;
            }
            y[4]=t-first;used++;
        }
        counts[j]=used-begin;
    }
    return used;
}
