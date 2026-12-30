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
