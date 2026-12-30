// Generate paired good and poor partner role assignments with a frozen task expert.
#include "turnout30.cpp"
namespace Local30 {
PUBLIC int vendor30(int num,const int*g,const Teacher*net,const int*index,const float*draws,int16_t*trace){
    n=1;
    int profits=0;
    for(int b=0;b<num;b++){
        auto ids=index+b*5;int i=ids[0],j=1-i,phase=ids[2],pos[2];pos[i]=ids[3];pos[j]=ids[4];
        Session ctx{g,i,ids[1],draws+b*400,net,1.f};
        reset24(pos);Plan p{};p.agent.initialize(all[0],i);
        for(int t=0;t<400;t++){
            if(t==phase)p.task=-1;
            auto f=trace+24*(b*400+t);auto &z=all[0];
            int a=p.steer(ctx),r=peers[ctx.index].sample(z,t,1.f,j,ctx.u[t]);
            f[0]=z.pose[i];f[1]=z.pose[j];f[2]=z.hand[i];f[3]=z.hand[j];f[4]=z.stage[0];f[5]=z.stage[1];
            f[6]=a;f[7]=r;f[11]=p.task;f[12]=p.begin==t;
            int c=p.update(ctx,a,r);
            f[8]=z.hand[i];f[9]=z.hand[j];f[10]=c;
            profits+=c;
        }
    }
    return profits;
}
}
