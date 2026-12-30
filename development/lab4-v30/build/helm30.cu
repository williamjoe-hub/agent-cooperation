using namespace pier;
using namespace helm;
struct Lane{Scene z;int dest[16];};
struct Episode{int turn,own,mate,peer;float temperature;int seed;};
extern "C" __global__ void pier_start(Lane* lanes,Episode*e,int n,int*info){
    int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=n)return;
    Scene z={};z.init(e[i].own,e[i].mate,e[i].turn);
    lanes[i].z=z;
    if(!i){info[0]=sizeof(Lane);info[1]=sizeof(Scene);info[2]=sizeof(Episode);}
}
extern "C" __global__ void pier_input(const int*g,Lane*lanes,float*features,float*prior,int n,int step,int span,int copies,int imitate){
    int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=n)return;
    Lane& cur=lanes[i];
    if(span>0&&step%span==0&&i%copies)cur.z=lanes[i-i%copies].z;
    encode(g,cur.z,features+i*FEAT,prior+i*PR,cur.dest);
}
/// PEER_BLOCK
extern "C" __global__ void pier_advance(const int*g,Lane*lanes,const float*logits,const float*prior,const int*peer,
        const float*uniforms,float*record,int n,int greedy,const unsigned char*demo,float eta,float shape,int*trace){
    int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=n)return;
    Lane &cur=lanes[i];Scene &z=cur.z;
    float *row=record+i*16;const float*y=logits+i*OUT,*h=prior+i*PR;
    float l[6],mass[6],prob=1.f;int a=4,b=4,task=-1;
    int t=z.t;
    if(demo){
        a=demo[4*i];b=demo[4*i+1];
        int goal=demo[4*i+2];
        for(int j=0;j<16;j++)if(cur.dest[j]==goal&&h[j]>-40.f){task=j;break;}
        if(demo[4*i+3]>19)task=-1;
    }else{
        int best=aggregate(y,h,l,mass);
        if(!greedy){
            float total=0,top=l[best];
            for(int j=0;j<6;j++){l[j]=expf((l[j]-top)*eta);total+=l[j];}
            float u=uniforms[2*i]*total;best=0;
            while(best<5&&u>=l[best]){u-=l[best];best++;}
            prob=l[best]/total;
        }
        a=best;b=peer[i];
    }
    int original=z.h[1],pos=z.p[1];int old=z.h[0],p=z.p[0];
    if(trace){
        int *f=trace+i*12;f[0]=p;f[1]=pos;f[2]=old;f[3]=original;f[4]=z.timer[0];f[5]=z.timer[1];
        f[6]=a;f[7]=b;f[8]=task;f[9]=z.stagnant;f[10]=z.amount[3];f[11]=z.amount[5];
    }
    int f,k,s,j;
    int choice=legal(g,z,a)?a:-1;
    z.tick(g,a,b,f,k,s,j);
    float reward=shape*(.161f*f+.147f*k)+(1.f-.63f*shape)*s-.00153f*j-.0016f*(z.dry>=32)-.002f*(z.stagnant>=5);
    int code=-1;
    if(original!=z.h[1]){
        int u=type(g,cell(g,pos));
        code=u==1?0:u==2?1:u==3||u==4?(original==3?2:3):u==5?4:original==1?5:6;
    }
    row[0]=choice;row[1]=prob;row[2]=demo?0.f:y[22];row[3]=reward;row[4]=s;row[5]=f;row[6]=k;row[7]=j;
    row[8]=code;row[9]=b;row[10]=z.dry;row[11]=task;row[12]=old!=z.h[0];row[13]=z.stagnant;row[14]=t;
    row[15]=z.h[0]==9;
}
