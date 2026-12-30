// Train a role-specific rescue policy from stalled exchanges. Only the training
// driver has access to sampled teammates. The deployed scorer uses in-episode events.
#include "porthost30.cpp"
#include <vector>

struct Shift {
    float a[48];
    float price(int j,const float*x,const float*h)const {
        if(h[j]<-40.f)return -1000.f;
        float s=h[j];
        bool from=x[0]>.5f,empty=x[8]>.5f,plate=x[10]>.5f,both=x[22]>.9f;
        bool ready=x[22]>.4f,late=x[6]>.5f;
        if(j<7){
            const float*r=h+16+64*j;
            bool dish=empty?r[18]>.5f:plate;
            s+=a[j+7*dish]+a[14]*r[1]+a[15]*r[2]+a[16]*r[20]+a[17]*r[21];
            s+=a[18]*r[23]+a[19]*r[6]+a[20]*r[5]+a[21]*r[22];
            s+=a[22]*r[26]+a[23]*(dish?r[49]:r[48]);
            s+=a[24]*(r[34]+r[35]-r[32]-r[33]);
            s+=a[25]*(x[121]>.68f)*r[6];
            s+=a[26]*r[55]+a[27]*r[14];
            if(dish)s+=a[28]+a[29]*float(ready)+a[30]*x[614];
            if(!from&&!empty)s+=a[31];
            if(from&&empty)s+=a[32];
            if(!from&&r[16]>.5f)s+=a[33];
            if(x[608]>1.4f)s+=a[34]*r[6]+a[35]*r[2];
        }else if(j==7||j==14)s+=a[36]+a[37]*x[611]+a[38]*x[24];
        else if(j==8)s+=a[39]+a[40]*x[25]+a[41]*x[612]+a[42]*x[27];
        else if(j==9||j==10)s+=a[43]*(j==9?1.f:-1.f)+a[44]*float(both);
        else if(j==12)s+=a[45];
        else if(j==13)s+=a[46]-.03f*x[608];
        else if(j==15)s+=a[47];
        if(late&&j==8&&ready&&x[612]>.5f)s+=.45f;
        return s;
    }
    int act(const int*g,Scene&z)const{
        if(z.macro<0){
            float x[896],r[1040];int dest[16];
            jun::describe(g,z,x,r,dest);
            int best=13,alt=13;float hi=-1.e8f,second=-1.e8f;
            for(int j=0;j<16;j++){
                float b=price(j,x,r);
                if(b>hi)alt=best,second=hi,best=j,hi=b;
                else if(b>second)alt=j,second=b;
            }
            if(((z.stagnant>=4&&z.stagnant%5==4)||(z.dry>=44&&z.dry%9==0))&&second>-40.f)best=alt;
            z.macro=best;z.goal=dest[best];z.began=z.t;
        }
        return z.action(g);
    }
};
struct Prefix{
    Scene z;
    World w;
    int count;
};
static std::vector<Prefix> start_cache;
PUBLIC int stock30(const int*g,int size,const int16_t*meta,const int16_t*trace){
    start_cache.clear();start_cache.resize(size);
    n=1;
    for(int b=0;b<size;b++){
        int i=meta[3*b],j=i^1,cut=meta[b*3+2];
        auto rec=trace+24*400*b;
        int pose[2];pose[i]=rec[0];pose[j]=rec[1];
        reset24(pose);
        Prefix&u=start_cache[b];u.count=0;
        Scene &z=u.z;z.init(pose[i],pose[j],i);
        for(int t=0;t<cut;t++){
            auto f=rec+24*t;
            if(z.p[0]!=f[0]||z.p[1]!=f[1]||z.h[0]!=f[2]||z.h[1]!=f[3])return -1-t;
            int a=f[6],r=f[7],fed,plated,sold,bump;
            z.tick(g,a,r,fed,plated,sold,bump);
            B raw[2][NF],u0[2];u0[i]=a;u0[j]=r;move24(u0,raw[0]);
            u.count+=sold;
        }
        u.w=all[0];
    }
    return 0;
}
PUBLIC int finish30(const int*g,int size,const int*idx,const int16_t*meta,const float*uniform,
        const Shift*policy,int16_t*res,int16_t*trace){
    n=1;
    for(int l=0;l<size;l++){
        int b=idx[l];
        const auto&v=start_cache[b];
        int i=meta[b*3],j=i^1,k=meta[b*3+1],cut=meta[b*3+2];
        Scene z=v.z;all[0]=v.w;
        int count=v.count,feed=0,plates=0,last=0,units=0;
        for(int t=cut;t<400;t++){
            int a=policy->act(g,z);
            int r=peers[k].sample(all[0],t,1.f,j,uniform[b*400+t]);
            if(trace){
                auto q=trace+4*(400*l+t);
                q[0]=a;q[1]=r;q[2]=z.macro;q[3]=z.goal;
            }
            int f,u,s,jam;z.tick(g,a,r,f,u,s,jam);
            B raw[2][NF],cmd[2];cmd[i]=a;cmd[j]=r;move24(cmd,raw[0]);
            count+=s;feed+=f;plates+=u;if(s)last=t;units+=s*(400-t);
        }
        auto o=res+5*l;o[0]=count;o[1]=feed;o[2]=plates;o[3]=last;o[4]=units;
    }
    return size;
}

