using namespace pier;
using uintx=unsigned int;
constexpr int NC=288;
struct Lane{Scene z;wake::Memory past;int dest[16];};
struct Episode{int turn,own,mate,peer;float temperature;int seed;};
extern "C" __global__ void pier_start(Lane* lanes,Episode*e,int n,int*info,const int*g,const unsigned char*plays,int cut){
    int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=n)return;
    Scene z={};z.init(e[i].own,e[i].mate,e[i].turn);
    // Only actions before the intervention instant are consumed.
    // Both players' observable transitions are reproduced, including all carried items.
    lanes[i].past.begin(nullptr,z);
    for(int t=0;t<cut;t++){
        int code=plays[t*n+i];int a=code%8,b=code/8;
        z.macro=-1;int u,v,r,h;lanes[i].past.watch(g,z);
        int q=z.p[1],old=z.h[1];
        z.tick(g,a,b,u,v,r,h);
        lanes[i].past.finish(g,z,q,old);
    }
    z.macro=-1;lanes[i].z=z;
    if(!i){info[0]=sizeof(Lane);info[1]=sizeof(Scene);info[2]=sizeof(Episode);}
}
extern "C" __global__ void pier_input(const int*g,Lane*lanes,float*features,float*prior,int n,int step,int span,int copies,int imitate){
    int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=n)return;
    Lane& cur=lanes[i];
    bool branch=span>0&&step%span==0;
    if(branch&&i%copies){cur.z=lanes[i-i%copies].z;cur.past=lanes[i-i%copies].past;}
    if(branch||imitate)cur.z.macro=-1;
    if(!strait::pending(g,cur.z)){
        float*x=features+i*transit::WIDTH;
        strait::describe(g,cur.z,x,prior+i*transit::STRIDE,cur.dest);
        cur.past.describe(g,cur.z,x,cur.dest);
        transit::apply(g,cur.z,x,prior+i*transit::STRIDE,cur.dest);
    }
}
constexpr int NN=96, NPARAM=L*26*NN+NN+NN*NN+NN+NN*6+6;
extern "C" __global__ void pier_peer(const int*g,const Lane*lanes,const Episode* e,
          const float*bank,const float*uniforms,int*result,int n){
    int i=blockIdx.x,j=threadIdx.x;
    if(i>=n)return;
    const Scene& z=lanes[i].z;
    const float *base=bank+e[i].peer*NPARAM;
    const float *A=base+j;
    const float *a=base+L*26*NN;
    const float *B=a+NN;const float *b=B+NN*NN;const float *C=b+NN;const float *c=C+NN*6;
    __shared__ float X[NN],Y[NN];
    __shared__ int cells[81],codes[81],num;
    if(j==0)num=0;
    __syncthreads();
    if(j<g[10]&&z.stock[j]){int h=atomicAdd(&num,1);cells[h]=j;codes[h]=z.stock[j];}
    float x=a[j];
    #pragma unroll
    for(int r=0;r<2;r++){
        int pose=z.p[1-r],h=z.h[1-r];
        const float *u=A+(pose/4)*26*NN;
        x+=u[NN*r]+u[NN*(2+4*r+pose%4)];
        if(h==3)x+=u[NN*23];
        if(h==5)x+=u[NN*22];
        if(h==9)x+=3.f*u[NN*18]+u[NN*21];
    }
    #pragma unroll
    for(int r=0;r<2;r++){
        int t=z.timer[r];
        const float *u=A+g[3+r]*26*NN;
        if(t>=20)x+=u[16*NN]*(23-t);
        else x+=3.f*u[18*NN]+u[20*NN]*t+(t==0?u[21*NN]:0.f);
    }
    __syncthreads();
    if(j==0){
        for(int h=1;h<num;h++){
            int key=cells[h],v=codes[h],p=h;
            while(p&&key<cells[p-1]){cells[p]=cells[p-1];codes[p]=codes[p-1];p--;}
            cells[p]=key;codes[p]=v;
        }
    }
    __syncthreads();
    for(int r=0;r<num;r++){
        const float *u=A+cells[r]*26*NN;int v=codes[r];
        x-=u[11*NN];
        x+=v==9?3.f*u[18*NN]+u[21*NN]:u[NN*(v==3?23:22)];
    }
    if(z.t>360)x+=A[25*NN];
    X[j]=tanhf(x);
    __syncthreads();
    float y=b[j];
    #pragma unroll 8
    for(int k=0;k<NN;k++)y+=X[k]*B[k*NN+j];
    Y[j]=tanhf(y);
    __syncthreads();
    if(j<6){
        float h=c[j];
        #pragma unroll 8
        for(int k=0;k<NN;k++)h+=Y[k]*C[k*6+j];
        X[j]=h;
    }
    __syncthreads();
    if(!j){
        float top=-1.e8f;
        for(int q=0;q<6;q++)top=fmaxf(top,X[q]);
        float s=0;
        for(int q=0;q<6;q++){s+=expf((X[q]-top)/e[i].temperature);X[q]=s;}
        int k=0;float u=uniforms[2*i+1]*s;
        while(k<5&&u>=X[k])k++;
        result[i]=k;
    }
}
extern "C" __global__ void pier_advance(const int*g,Lane*lanes,const float*logits,const float*prior,const int*peer,
        const float*uniforms,float*record,int n,int greedy,const unsigned char*demo,float eta,float shape,int*trace){
    int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=n)return;
    Lane &cur=lanes[i];Scene &z=cur.z;
    float *row=record+i*16;const float*y=logits+i*NC,*h=prior+i*transit::STRIDE;
    float prob=1.f;int choice=-1;
    int t=z.t,b=peer[i],a=4,baseMove=4;
    if(strait::pending(g,z)){
        a=baseMove=z.action(g);
    }else{
        float random=uniforms[2*i];
        int fixed=z.macro>=0;
        const int branch=greedy==2 && random<0.f?int(-random)-1:0;
        bool changeCourse=false;
        if(!fixed){
            float top=-1.e22f,l[16],total=0.f;int best=0;
            #pragma unroll
            for(int r=0;r<16;r++){
                l[r]=transit::score(y,h,r)*eta;
                if(l[r]>top){top=l[r];best=r;}
            }
            #pragma unroll
            for(int j=0;j<16;j++){l[j]=expf(l[j]-top);total+=l[j];}
            if(!greedy){
                float u=fminf(random,.99999988f)*total;best=0;
                while(best<15&&u>=l[best]){u-=l[best];best++;}
                prob=l[best]/total;
                random=fminf(.99999988f,u/fmaxf(l[best],1.e-25f));
            }
            if(greedy==2&&branch){
                int ranked[5]={-1,-1,-1,-1,-1};
                float scores[5]={-10000.f,-10000.f,-10000.f,-10000.f,-10000.f};
                int different=-1,first=strait::greedy(y,h,best);float value=-1.e7f;
                int turns=0;
                for(int a=0;a<6;a++)turns+=h[strait::BASE+best*6+a]>-40.f;
                for(int r=0;r<16;r++)if(r!=best&&h[r]>-40.f){
                    float v=transit::score(y,h,r);
                    if(strait::greedy(y,h,r)!=first&&v>value)value=v,different=r;
                    int id=r;
                    for(int j=0;j<5;j++)if(v>scores[j]){
                        float temp=scores[j];scores[j]=v;v=temp;
                        int u=ranked[j];ranked[j]=id;id=u;
                    }
                }
                changeCourse=branch==3&&turns>1;
                int alt=branch==5&&different>=0?different:ranked[min(4,branch-1)];
                if(!changeCourse&&alt>=0&&transit::score(y,h,alt)>transit::score(y,h,best)-13.f)
                    best=alt;
            }else if(greedy==2&&((z.stagnant>=3&&z.stagnant%4==3)||(z.dry>=29&&z.dry%5==0))){
                int alt=-1;float top=-1.e8f;
                for(int r=0;r<16;r++)if(best!=r&&h[r]>-40.f){
                    float u=transit::score(y,h,r);
                    if(u>top)alt=r,top=u;
                }
                if(alt>=0)best=alt;
            }
            z.macro=best;z.goal=cur.dest[best];z.began=t;
        }
        baseMove=z.action(g);
        int count=0;
        const float*r=h+strait::BASE+6*z.macro;
        for(int k=0;k<6;k++)count+=(r[k]>-40.f);
        if(count>1){
            float top=-1.e22f,l[6],total=0.f;int best=0;
            #pragma unroll
            for(int j=0;j<6;j++){
                l[j]=strait::score(y,h,z.macro,j)*eta;
                if(l[j]>top)top=l[j],best=j;
            }
            #pragma unroll
            for(int j=0;j<6;j++){l[j]=expf(l[j]-top);total+=l[j];}
            if(!greedy){
                float u=random*total;best=0;
                while(best<5&&u>=l[best]){u-=l[best];best++;}
                prob*=l[best]/total;
            }
            if(changeCourse){
                float score=-1.e8f;int k=-1;
                for(int r=0;r<6;r++)if(r!=best){
                    float v=strait::score(y,h,z.macro,r);
                    if(v>score)score=v,k=r;
                }
                if(score>-40.f)best=k;
            }
            a=best;
        }else a=baseMove;
        if(!fixed||count>1)choice=z.macro+16*a+96*fixed;
    }
    int original=z.h[1],pos=z.p[1];
    if(trace){
        int *f=trace+i*12;f[0]=z.p[0];f[1]=z.p[1];f[2]=z.h[0];f[3]=z.h[1];f[4]=z.timer[0];f[5]=z.timer[1];
        f[6]=a;f[7]=b;f[8]=choice;f[9]=z.goal;f[10]=z.amount[3];f[11]=z.amount[5];
    }
    int f,k,s,j;

    cur.past.watch(g,z); z.tick(g,a,b,f,k,s,j);
    int target=cur.past.finish(g,z,pos,original);
    float reward=shape*(.161f*f+.147f*k)+(1.f-.63f*shape)*s-.00093f*j-.0015f*(z.dry>=32)-.0018f*(z.stagnant>=5);
    // Distinguish short intentional waits from two agents blocking each other.
    reward-=.0018f*j+.0024f*(j&&original==9)+.0018f*(z.blocked[1]>1);
    reward-=.00061f*(a==4&&baseMove!=4);
    reward-=.0012f*(z.h[1]==9&&z.still[1]>4&&j);
    reward-=.00065f*(z.still[0]>1&&z.h[0]!=5&&z.stagnant>1);
    int code=-1;
    if(original!=z.h[1]){
        int u=type(g,cell(g,pos));
        code=u==1?0:u==2?1:u==3||u==4?(original==3?2:3):u==5?4:original==1?5:6;
    }
    row[0]=choice;row[1]=prob;row[2]=y[16];row[3]=reward;row[4]=s;row[5]=f;row[6]=k;row[7]=j;
    row[8]=code;row[9]=b;row[10]=z.dry;row[11]=0.f;row[12]=a!=baseMove;row[13]=z.blocked[1]>0;row[14]=t;
    // Log scores at the actual fork. They will be used as a prior for
    // the odds of each alternative vs the unmodified current policy.
    if(greedy==2&&choice>=0&&uniforms[2*i]<0.f){
        row[12]=transit::score(y,h,choice%16);
        row[13]=strait::score(y,h,choice%16,a);
    }
    row[15]=target;
}
