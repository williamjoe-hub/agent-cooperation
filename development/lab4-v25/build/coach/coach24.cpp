#include "gym24.cpp"
static float zone[MAXF*4][5]; // onion,plate,goal,pot0,pot1
PUBLIC void distances24(const float *x){memcpy(zone,x,length*4*5*sizeof(float));}
PUBLIC void shape24(float*phi){
    for(int j=0;j<n;j++){
        auto&z=all[j];
        int due=std::min(z.stage[0],z.stage[1]);
        int maxp=n_pots==1?z.stage[0]:std::max(z.stage[0],z.stage[1]);
        for(int i=0;i<2;i++){
            float *d=zone[z.pose[i]];
            int h=z.hand[i],mate=z.hand[i^1];
            float w=0;
            if(h==1){
                float want=d[0];
                if(due<=20&&mate!=5){
                    float next=std::min(3.f,std::max(0.f,(due-7)*.4f));
                    want=(maxp<=20?d[1]:std::min(want,d[1]+next));
                }
                w=-want;
            }else if(h==3){
                float eta=9;
                for(int b=0;b<n_pots;b++)if(z.stage[b]>20)eta=std::min(eta,d[3+b]);
                w=1.5f-eta;
            }else if(h==5){
                float eta=9;
                for(int b=0;b<n_pots;b++)if(z.stage[b]<=20)eta=std::min(eta,d[3+b]);
                w=2-eta;
            }else if(h==9)w=4-d[2];
            *phi++=std::max(-9.f,w);
        }
    }
}

