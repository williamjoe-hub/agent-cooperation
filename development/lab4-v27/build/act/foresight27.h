// Learn the short-horizon behavior of an independent cook from public transitions.
// No access to their action id at test time. Label collection is training only.
constexpr int HEADS27=12;
constexpr int caps27[]={6,10,4,4,4,7,7,9,9,8,6,6};
struct Prospect27{
    float A[NIN][80],a[80],B[80][48],b[48],C[48][80],c[80];
    void infer(float*x)const{
        float m[80],u[48],v[80];
        memcpy(m,a,sizeof a);memcpy(u,b,sizeof b);memcpy(v,c,sizeof c);
        for(int j=0;j<NIN;j++)if(x[j])for(int k=0;k<80;k++)m[k]+=x[j]*A[j][k];
        for(int j=0;j<80;j++){float s=tanhf(m[j]);for(int k=0;k<48;k++)u[k]+=s*B[j][k];}
        for(int j=0;j<48;j++){
            float s=tanhf(u[j]);x[BASE27+j]=s*.53f;
            for(int k=0;k<80;k++)v[k]+=s*C[j][k];
        }
        int k=0;
        for(int count:caps27){
            float z=*max_element(v+k,v+k+count);float sum=0.f;
            for(int j=k;j<k+count;j++){v[j]=expf(v[j]-z);sum+=v[j];}
            for(int j=k;j<k+count;j++)x[BASE27+48+j]=(v[j]/sum-1.f/count)*2.1f;
            k+=count;
        }assert(k==80);
    }
};
static Prospect27 glance27;
PUBLIC void load27(const float*weights){memcpy(&glance27,weights,sizeof(Prospect27));}
static int kind27(int h){return h==1?0:h==3?1:h==5?2:3;}
static int ev27(const World&x,const World&z,int j){
    int h=x.hand[j],g=z.hand[j],s=x.pose[j],c=s/4+offset[s%4];
    if(h==g)return -1;
    return h==1?(g==3?0:g==5?1:6):g==9?3:board[c]==8?2:board[c]==7?4:5;
}
struct Seer: Pace{
    int hist[10]={},picked[4]={};
    void note(const World&x,const World&z,int i,int a,int t){
        int j=i^1,from=x.pose[j],to=z.pose[j],event=ev27(x,z,j);
        int code=event>=0?5:from==to?4:from/4!=to/4?to%4:6+to%4;
        for(int r=9;r>0;r--)hist[r]=hist[r-1];
        hist[0]=code+1;
        if(event>=0){for(int r=3;r>0;r--)picked[r]=picked[r-1];picked[0]=event+1;}
        Pace::note(x,z,i,a,t);
    }
    void original(const World&z,int i,int t,float*f,float*h){
        int count=Pace::features(z,i,t,f,h);
        assert(count<=BASE27);fill(f+count,f+NIN,0.f);
        for(int r=0;r<10;r++)if(hist[r])f[BASE27+10*r+hist[r]-1]=1.f;
        for(int r=0;r<4;r++)if(picked[r])f[BASE27+100+7*r+picked[r]-1]=1.f;
    }
    int features(const World&z,int i,int t,float*f,float*h){
        original(z,i,t,f,h);glance27.infer(f);return NIN;
    }
};
EXEC25(NIN,80,48,18,16,Seer)
using forkmemory=Seer;
#include "resume25.h"

namespace horizon27 {
using Mentor=Policy25<BASE27,80,48,18>;
int location(int end,int begin,int r){
    return r+clamp(end-begin,-r,r);
}
int mark(const World&v,const World&z,int j){
    int d=ev27(v,z,j);if(d<0)return -1;
    int s=v.pose[j],c=s/4+offset[s%4];
    if(d==0)return board[c]==2?5:0;
    if(d==1)return board[c]==2?6:1;
    if(d==2)return 2;
    if(d==3)return 3;
    if(d==4)return 4;
    if(d==6)return 7;
    return 8;
}
}
PUBLIC int guide27(int seed,int nrows,int jump,const int*initial,const int*opponents,const float*temps,
        const float*teachers,int nt,float*obs,int16_t*labs,float*report){
    using namespace horizon27;
    int used=0;n=1;rg.seed(seed);
    for(int b=0;b<nrows;b++){
        reset24(initial+2*b);
        int i=b%2,j=1-i,q=opponents[b],begin=0,p=-1,score=0;
        int offset27=rg()%jump;
        Seer m;m.initialize(all[0],i);
        bool greedy=rand25()<.76f;
        const Mentor* net=reinterpret_cast<const Mentor*>(teachers)+rg()%nt;
        World path[401];int a2[400];
        for(int t=0;t<400;t++){
            World z=all[0];path[t]=z;
            int a=p>=0?m.action(z,i,t,p,t-begin):-1;
            float x[NIN+32],h[NA];
            if(t%jump==offset27){
                Seer w=m;
                w.original(z,i,t,obs+size_t(used)*NIN,h);used++;
            }
            if(a<0){
                m.original(z,i,t,x,h);
                p=net->choose(x,h,rand25(),greedy);begin=t;
                a=m.action(z,i,t,p,0);if(a<0)a=4;
            }
            if(rand25()<.011f)a=rg()%5;
            B moves[2],logs[2][NF];
            moves[i]=a;moves[j]=a2[t]=peers[q].sample(z,t,temps[b],j,rand25());
            move24(moves,logs[0]);
            score+=logs[0][5]+logs[1][5];m.note(z,all[0],i,a,t+1);
            if(m.interrupt(z,all[0],i,a,t-begin+1,p))p=-1;
        }
        path[400]=all[0];report[b]=score;
        int index=used-(399-offset27)/jump-1;
        for(int t=offset27;t<400;t+=jump){
            int16_t*v=labs+HEADS27*index++;fill(v,v+HEADS27,-1);
            v[0]=a2[t];v[1]=9;v[9]=7;v[10]=5;v[11]=5;
            int changes=0;
            for(int n=t;n<min(t+38,400);n++){
                int y=mark(path[n],path[n+1],j);if(y<0)continue;
                int delay=n-t;
                if(changes++==0){
                    v[1]=y;v[10]=delay<1?0:delay<3?1:delay<5?2:delay<9?3:delay<15?4:5;
                }
                if(y==2||y==3||y==4){
                    int s=path[n].pose[j],c=s/4+offset[s%4];
                    v[9]=y==4?4:pot[c]+(y==2?0:2);
                    v[11]=delay<3?0:delay<7?1:delay<11?2:delay<16?3:delay<25?4:5;
                    break;
                }
            }
            if(v[9]==7){
                if(changes>=3)v[9]=5;else if(changes>0)v[9]=6;
            }
            int jh=2;
            for(int dt:{4,9,16}){
                if(t+dt<=400)v[jh]=kind27(path[t+dt].hand[j]);
                jh++;
            }
            for(int dt:{3,8}){
                if(t+dt<=400){
                    int r=dt==3?3:4,from=path[t].pose[j]/4,at=path[t+dt].pose[j]/4;
                    v[jh]=location(at%width,from%width,r);
                    v[jh+1]=location(at/width,from/width,r);
                }
                jh+=2;
            }
            for(int h=0;h<HEADS27;h++)assert(v[h]<caps27[h]);
        }
        assert(index==used);
    }
    return used;
}

