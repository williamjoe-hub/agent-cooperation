// Policy-selection parity and closed-loop evaluations of recorded, observable prefixes.
namespace learn27 {
int select27(const float*x,int d,const float*net,int prev,const float*prior,float bias,float*out){
    int dx=d+nopt*31;
    auto B=net+dx*96+96;
    auto C=B+96*48+48;
    float a[96],b[48],p[12];
    memcpy(a,B-96,sizeof(a));memcpy(b,C-48,sizeof(b));
    memcpy(p,C+48*nopt,sizeof(float)*nopt);
    for(int i=0;i<dx;i++)if(x[i])for(int j=0;j<96;j++)a[j]+=x[i]*net[i*96+j];
    for(int i=0;i<96;i++){
        float v=tanhf(a[i]);for(int j=0;j<48;j++)b[j]+=v*B[48*i+j];
    }
    int best=0;float high=-1.e9f;
    for(int i=0;i<48;i++){
        float v=tanhf(b[i]);for(int j=0;j<nopt;j++)p[j]+=v*C[nopt*i+j];
    }
    for(int j=0;j<nopt;j++){
        float v=p[j]+prior[j]+(prev==j?bias:0.f);
        if(out)out[j]=p[j];
        if(v>high)high=v,best=j;
    }
    return best;
}
}
PUBLIC int decision27(int nrow,const int16_t*info,const float*random,const int16_t*history,const float*net,const float*params,int16_t*result,int16_t*trace,float*check){
    using namespace learn27;
    n=1;
    int err=0;
    for(int b=0;b<nrow;b++){
        int i=info[3*b],q=info[3*b+1],start=info[3*b+2],j=1-i;
        const int16_t*log=history+24*400*b;
        int v[2];v[i]=log[0];v[j]=log[1];reset24(v);
        State s{};s.prepare(all[0],i);
        int nxt=start,exp=-1,points=0,blocked=0,count=0,flips=0,last=0;
        for(int t=0;t<400;t++){
            World z=all[0];
            auto r=log+24*t;
            if(t<=start&&!equivalent(z,r,i))return -(t+1);
            int act=r[6];
            if(t>=start){
                if(t>=nxt||(params[2]>0&&s.m.empty>=params[2]&&t-last>=14)){
                    float data[NIN+capacity*extra];
                    Trial tmp{s,z,i,q,t,1.f,nullptr};
                    tmp.features(data);
                    auto dst=check?check+size_t(400*b+t)*(NIN+32*nopt):nullptr;
                    if(dst)memcpy(dst,data,sizeof(float)*(NIN+extra*nopt));
                    int y=select27(data,NIN,net,exp,params+3,params[1],dst?dst+NIN+nopt*31:nullptr);
                    flips+=(exp>=0&&y!=exp);exp=y;
                    s.pick=-1;count++;
                    last=t;nxt=t+int(params[0]);
                }
                act=s.move(z,i,t,exp);
            }
            B cmd[2],raw[2][NF];cmd[i]=act;
            int u=peers[q].sample(z,t,1.f,j,random[b*400+t]);
            if(t<start&&u!=r[7])err++;
            cmd[j]=(t<start?r[7]:u);
            move24(cmd,raw[0]);s.advance(z,i,t,act);
            points+=raw[0][5]+raw[1][5];
            blocked+=raw[i][8];
            if(trace){auto out=trace+(400*b+t)*4;out[0]=act;out[1]=cmd[j];out[2]=exp;out[3]=points;}
        }
        auto x=result+5*b;
        x[0]=points;x[1]=count;x[2]=flips;x[3]=blocked;x[4]=exp;
    }
    return err;
}
