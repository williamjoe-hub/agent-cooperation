using namespace pier;
using uintx=unsigned int;
constexpr int NC=160;
struct Lane{Scene z;int dest[16];int birth[7],from;};
struct Episode{int turn,own,mate,peer;float temperature;int seed;};
extern "C" __global__ void pier_start(Lane* lanes,Episode*e,int n,int*info){
    int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=n)return;
    Scene z={};z.init(e[i].own,e[i].mate,e[i].turn);
    lanes[i].z=z;
    for(int k=0;k<7;k++)lanes[i].birth[k]=-1;
    lanes[i].from=-1;
    if(!i){info[0]=sizeof(Lane);info[1]=sizeof(Scene);info[2]=sizeof(Episode);}
}
extern "C" __global__ void pier_input(const int*g,Lane*lanes,float*features,float*prior,int n,int step,int span,int copies,int imitate){
    int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=n)return;
    Lane& cur=lanes[i];
    bool branch=span>0&&step%span==0;
    if(branch&&i%copies)cur.z=lanes[i-i%copies].z;
    if(branch||imitate){
        cur.z.macro=-1;
        // Credit is confined to a single uninterrupted interval.
        for(int k=0;k<7;k++)cur.birth[k]=-1;
        cur.from=-1;
    }
    if(cur.z.macro<0)jun::describe(g,cur.z,features+i*jun::NFIELDS,prior+i*jun::STRIDE,cur.dest);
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
    Lane &cur=lanes[i];Scene &z=cur.z;
    float *row=record+i*16;const float*y=logits+i*NC,*h=prior+i*jun::STRIDE;
    float prob=1.f;int choice=-1;
    if(z.macro<0){
        int best=0;float l[16],top=-1.e20f,total=0.f;
        #pragma unroll
        for(int j=0;j<16;j++){
            l[j]=jun::evaluate(y,h,j)*eta;
            if(l[j]>top){top=l[j];best=j;}
        }
        #pragma unroll
        for(int j=0;j<16;j++){l[j]=expf(l[j]-top);total+=l[j];}
        if(!greedy){
            float u=uniforms[2*i]*total;best=0;
            while(best<15&&u>=l[best]){u-=l[best];best++;}
        }
        if(demo){
            int goal=demo[4*i+2];best=-1;
            for(int r=0;r<16;r++)if(goal==cur.dest[r]&&h[r]>-40.f){best=r;break;}
            if(demo[4*i+3]>19)best=-1;
        }
        if(best>=0){
            if(!greedy)prob=l[best]/total;
            choice=z.macro=best;
            z.goal=cur.dest[best];z.began=z.t;
        }
    }
    int t=z.t;
    int a=demo?demo[4*i]:z.action(g), b=demo?demo[4*i+1]:peer[i];
    int original=z.h[1],pos=z.p[1];
    if(trace){
        int *f=trace+i*12;f[0]=z.p[0];f[1]=z.p[1];f[2]=z.h[0];f[3]=z.h[1];f[4]=z.timer[0];f[5]=z.timer[1];
        f[6]=a;f[7]=b;f[8]=choice;f[9]=z.goal;f[10]=z.amount[3];f[11]=z.amount[5];
    }
    int f,k,s,j;

    int my=z.h[0],own=z.p[0];
    z.tick(g,a,b,f,k,s,j);
    float reward=shape*(.161f*f+.147f*k)+(1.f-.63f*shape)*s-.00093f*j-.0015f*(z.dry>=32)-.0018f*(z.stagnant>=5);
    reward-=.0012f*(z.h[1]==9&&z.still[1]>4&&j);
    reward-=.00065f*(z.still[0]>1&&z.h[0]!=5&&z.stagnant>1);
    int code=-1;
    if(original!=z.h[1]){
        int u=type(g,cell(g,pos));
        code=u==1?0:u==2?1:u==3||u==4?(original==3?2:3):u==5?4:original==1?5:6;
    }
    row[0]=choice;row[1]=prob;row[2]=y[16];row[3]=reward;row[4]=s;row[5]=f;row[6]=k;row[7]=j;
    row[8]=code;row[9]=b;row[10]=z.dry;row[11]=row[12]=row[13]=0.f;row[14]=t;
    row[12]=7.f;row[13]=7.f;row[15]=-1.f;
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
    }
}
