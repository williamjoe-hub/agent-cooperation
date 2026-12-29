// Offline counterfactual evaluation: keep identical random uniforms and positions, then fork both agents.
static bool equivalent(const World& z,const int16_t*f,int i){
    return z.pose[i]==f[0]&&z.pose[1-i]==f[1]&&z.hand[i]==f[2]&&z.hand[1-i]==f[3]&&z.stage[0]==f[4]&&z.stage[1]==f[5];
}
PUBLIC int resume25(int nrow,const int16_t*info,const float*uniforms,const int16_t*trace,const Fn*policy,int16_t*result,int16_t*out,int config){
    n=1;
    int norm=0;
    for(int b=0;b<nrow;b++){
        const auto info25=info+3*b;
        int i=info25[0],j=1-i,k=info25[1],fork=info25[2]%500,kind=info25[2]/500;
        int lastmodel=kind;
        const auto orig=trace+24*400*b;
        int v[2];v[i]=orig[0];v[j]=orig[1];
        if(fork==400){
            int orders=0;
            for(int u=0;u<400;u++)orders+=orig[u*24+10];
            result[6*b]=orders;continue;
        }
        reset24(v);
        int pick=-1,began=0,decisions=0,zero=0,score=0,miss=0,poor=0;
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
                    int pickmodel=combine26(mem,z,i,t,kind,config);
                    const Fn *head=policy+pickmodel;
                    pick=head->choose(x,h,0,true);lastmodel=pickmodel;
                    if( ((stuck>=3&&stuck%4==3)||cold>=28&&cold%5==3||twice>=7&&t%5==0)){
                        int last=pick;
                        h[pick]-=100.f;int alt=head->choose(x,h,0,true);
                        if(h[alt]>-40.f)pick=alt;
                    }
                    began=t;a=mem.action(z,i,t,pick,0);decisions++;
                    if(a<0)a=4;
                }
            }
            float u=uniforms[400*b+t];
            int r=t<fork?f[7]:peers[k].sample(z,t,1.f,j,u);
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
        auto ptr=result+6*b;ptr[0]=score;ptr[1]=decisions;ptr[2]=lastmodel;ptr[3]=jams;ptr[4]=poor;ptr[5]=run;
        norm+=miss;
    }
    return norm;
}
