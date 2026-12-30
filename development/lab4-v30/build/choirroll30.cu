using namespace pier;
using uintx=unsigned int;
constexpr int NC=288;
struct Lane{Scene z;wake::Memory past;int dest[16];};
struct Episode{int turn,own,mate,peer;float temperature;int seed;};
extern "C" __global__ void pier_start(Lane* lanes,Episode*e,int n,int*info){
    int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=n)return;
    Scene z={};z.init(e[i].own,e[i].mate,e[i].turn);
    lanes[i].z=z;lanes[i].past.begin(nullptr,z);
    if(!i){info[0]=sizeof(Lane);info[1]=sizeof(Scene);info[2]=sizeof(Episode);}
}
extern "C" __global__ void pier_input(const int*g,Lane*lanes,float*features,float*prior,int n,int step,int span,int copies,int imitate){
    int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=n)return;
    Lane& cur=lanes[i];
    bool branch=span>0&&step%span==0;
    if(branch&&i%copies){cur.z=lanes[i-i%copies].z;cur.past=lanes[i-i%copies].past;}
    cur.z.macro=-1;
    if(!strait::pending(g,cur.z)){
        float*x=features+i*transit::WIDTH;
        strait::describe(g,cur.z,x,prior+i*transit::STRIDE,cur.dest);
        cur.past.describe(g,cur.z,x,cur.dest);
        transit::apply(g,cur.z,x,prior+i*transit::STRIDE,cur.dest);
        choir::context(g,cur.z,prior+i*transit::STRIDE);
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
    choir::Mix m;
    m.run(y,h,greedy?1.f:eta);
    int branch=(greedy==2&&uniforms[2*i]<0.f)?int(-uniforms[2*i])-1:0;
    if(greedy&&branch==0&&((z.stagnant>=3&&z.stagnant%4==3)||(z.dry>=29&&z.dry%5==0)))branch=1;
    baseMove=m.pick(0);
    a=greedy?m.pick(branch):m.select(uniforms[2*i]);
    choice=a;prob=m.p[a];
    int reversal=(a<4&&go(g,z.p[0],a)/4==z.prior[0]&&z.quiet[0]>=2);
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
    reward-=.00058f*(a==4&&baseMove!=4)+.0013f*reversal;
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
        row[12]=logf(fmaxf(1.e-9f,m.p[choice]));
        row[13]=0.f;
    }
    row[15]=target;
}
