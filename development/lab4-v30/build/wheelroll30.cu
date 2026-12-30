using namespace pier;
using uintx=unsigned int;
struct Lane{Scene z;wheel::Trace past;};
struct Episode{int turn,own,mate,peer;float temperature;int seed;};
extern "C" __global__ void pier_start(Lane*lanes,const Episode*e,int n,int*info){
    int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=n)return;
    Lane cur{};cur.z.init(e[i].own,e[i].mate,e[i].turn);
    lanes[i]=cur;
    if(!i){info[0]=sizeof(Lane);info[1]=sizeof(Scene);info[2]=sizeof(Episode);}
}
extern "C" __global__ void pier_input(const int*g,Lane*lanes,float*features,float*prior,int n,int step,int span,int copies,int imitate){
    int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=n)return;
    if(span>0&&step%span==0&&i%copies)lanes[i]=lanes[i-i%copies];
    Lane &cur=lanes[i];
    cur.past.view(g,cur.z,features+i*1024,prior+i*16);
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
    Lane&cur=lanes[i];Scene&z=cur.z;
    float *row=record+i*16;
    const float*y=logits+i*64,*h=prior+i*16;
    int t=z.t,s=z.p[0],q=z.p[1],u=z.h[0],v=z.h[1];
    int a=4,b=0,best=-1;
    float prob=1.f,critic=0.f;
    if(demo){
        a=demo[4*i];b=demo[4*i+1];
        for(int r=0;r<5;r++)if(int(h[8+r])==a&&h[r]>-40.f)best=r;
        if(best<0&&z.h[0]==5&&a==5&&h[4]>0)best=4;
    }else{
        b=peer[i];critic=y[16];best=wheel::best(y,h);
        if(!greedy){
            float high=eta*(y[best]+h[best]),total=0.f,ps[5];
            for(int r=0;r<5;r++){ps[r]=expf(eta*(y[r]+h[r])-high);total+=ps[r];}
            float u=fminf(.9999999f,uniforms[2*i])*total;
            int k=0;while(k<4&&u>=ps[k]){u-=ps[k];++k;}
            best=k;prob=ps[k]/total;
        }
        a=(int)h[8+best];
    }
    if(trace){
        int *f=trace+i*12;f[0]=s;f[1]=q;f[2]=u;f[3]=v;f[4]=z.timer[0];f[5]=z.timer[1];
        f[6]=a;f[7]=b;f[8]=best;f[9]=int(h[13]);f[10]=z.amount[3];f[11]=z.amount[5];
    }
    int fed,cooked,sold,jam;
    z.tick(g,a,b,fed,cooked,sold,jam);
    cur.past.record(g,z,s,q,u,v);
    int direction=cur.past.turn[1][t&7];
    int motion=direction==2?4:direction?(direction==int(h[13])?0:1):z.p[1]!=q?2:3;
    int selfEvent=z.h[0]==u?-1:z.recent[0][0]-1;
    int allyEvent=z.h[1]==v?-1:z.recent[1][0]-1;
    // Split one unit of credit across fills, scoops, and the final delivery.
    float reward=(1.f-shape*.584f)*sold+shape*(.148f*fed+.14f*cooked);
    reward-=.0025f*jam+.0011f*(z.dry>=32)+.002f*(z.stagnant>=4);
    reward-=.00085f*(a==4&&u!=5)+.0022f*(jam&&v==9)+.001f*(selfEvent==5&&u==9);
    row[0]=best;row[1]=prob;row[2]=critic;row[3]=reward;
    row[4]=sold;row[5]=fed;row[6]=cooked;row[7]=jam;
    row[8]=allyEvent;row[9]=selfEvent;row[10]=z.dry;row[11]=0.f;row[12]=motion;
    row[13]=z.stagnant>=3;row[14]=z.p[0]/4==s/4;row[15]=u==9;
}
