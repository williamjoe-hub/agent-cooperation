#include "mixture14.h"
int group_id;
struct Population {
   Contender imit;
   int which;float jitter,tau;
   void start(int fixed){
       // Skill specialists span precise rules, noisy imitation and dense spatial policies.
       int v=gen()%100;
       which=group_id==0?0:group_id==1?(v<12?0:1):group_id==2?(v<27?1:2):group_id==3?1:(v<33?0:v<67?1:2);
       if(fixed>=0)which=group_id==0?0:group_id==1||group_id==3?1:group_id==2?2:fixed%3;
       imit.start(int(gen()%peers));
       if(which==2){which=2+int(gen()%countpg);}
       if(which==0){
           jitter=(style==0?.05f:style==1?.035f:.025f)*(.6f+.8f*randf());
       }else if(which==1){
           imit.temp*=.98f;imit.noise*=.85f;
       }else{tau=.65f+.7f*randf();jitter=randf()<.6f?0:.1f*randf();}
   }
   int act(const State&z,int t){
       if(which==1)return imit.act(z,t);
       if(randf()<jitter)return gen()%5;
       if(which>1)return pgset[which-2].sample(z,t,tau);
       int a=intent(z);
       if(a>=0)return a;
       return randf()<(a==-1?.15f:style==2?.10f:.25f)?gen()%5:4;
   }
};
