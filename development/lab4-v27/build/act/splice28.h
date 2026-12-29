PUBLIC int resume28(int nrow,const int16_t*info,const float*uniforms,const int16_t*trace,const Fn*policy,int16_t*result,int16_t*out,int config){
    int opt=config>>1;int cutoff=1+(opt>>8);config&=1;
    n=1;
    int norm=0;
    for(int b=0;b<nrow;b++){
        const auto info25=info+3*b;
        int i=info25[0],j=1-i,k=info25[1],fork=info25[2];
        const auto orig=trace+24*400*b;
        int v[2];v[i]=orig[0];v[j]=orig[1];
        reset24(v);
        int pick=-1,began=0,decisions=0,zero=0,score=0,miss=0,poor=0;
        int count28=0,change28=0,prev=-1;
        int jams=0,cold=0,run=0,stuck=0,twice=0;
        forkmemory mem;mem.initialize(all[0],i);
        for(int t=0;t<400;t++){
            const auto f=orig+t*24;
            auto z=all[0];
            int a=f[6];
            if(t<=fork&&!equivalent(z,f,i))return -(t+1);
            if(t>=fork){
                a=pick<0?-1:mem.action(z,i,t,pick,t-began);
                if(a<0){
                    float x[NIN+16],h[NA];int used=mem.features(z,i,t,x,h);
                    if(used>NIN)return -1010;
                    fill(x+used,x+NIN,0.f);
                    pick=policy->choose(x,h,0,true);
                    if(config>0 && ((stuck>=3&&stuck%4==3)||cold>=28&&cold%5==3||twice>=7&&t%5==0)){
                        int last=pick;
                        h[pick]-=100.f;int alt=policy->choose(x,h,0,true);
                        if(h[alt]>-40.f)pick=alt;
                    }
                    began=t;a=mem.action(z,i,t,pick,0);decisions++;
                    if(a<0)a=4;
                }
            }
            if(t>=fork&&stuck<5&&twice<3&&(!(opt&1)||cold<26)&&(!(opt&2)||t>=296)&&(!(opt&4)||cold>=10||t>300)&&(!(opt&8)||z.hand[i]==1)&&(!(opt&16)||cold<40)&&(!(opt&64)||stuck<2)&&(!(opt&128)||t<300)){
                int move=opts28::option(z,i,t,cutoff,opt);
                if(move>=0&&!(move==prev&&stuck>=2&&move!=4)){
                    count28++;change28+=move!=a;pick=-1;a=move;
                }
            }
            prev=a;
            float u=uniforms[400*b+t];
            int r=peers[k].sample(z,t,1.f,j,u);
            if(t<fork&&f[7]!=r)miss++;
            if(t<fork)r=f[7];
            B actions[2],raw[2][NF];
            actions[i]=a;actions[j]=r;
            move24(actions,raw[0]);
            mem.note(z,all[0],i,a,t+1);
            if(t>=fork&&mem.interrupt(z,all[0],i,a,t+1-began,pick))pick=-1;
            score+=raw[0][5]+raw[1][5];
            jams+=raw[i][8];
            twice=raw[i][8]?twice+1:0;
            stuck=all[0].pose[i]==z.pose[i]&&all[0].hand[i]==z.hand[i]?stuck+1:0;
            bool act=raw[0][2]||raw[1][2]||raw[0][4]||raw[1][4]||raw[0][5]||raw[1][5];
            cold=act?0:cold+1;
            poor+=cold>=34;run=max(run,cold);
            if(out){auto y=out+(400*b+t)*4;y[0]=a;y[1]=r;y[2]=score;y[3]=pick;}
        }
        auto ptr=result+6*b;ptr[0]=score;ptr[1]=decisions;ptr[2]=miss;ptr[3]=count28;ptr[4]=change28;ptr[5]=run;
        norm+=miss;
    }
    return norm;
}
