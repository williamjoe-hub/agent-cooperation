// Generate on-policy training states using the known greedy partner model.
// The role in the search state is always 0 for the trainee.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define REACTION_LIB
#include "reaction.cpp"
#undef REACTION_LIB
#pragma GCC diagnostic pop

inline U sid(const State&z){return code(z)|(U(ownRole)<<60);}
State unpack(U id){
 State z{};
 z.items=uint32_t((id>>34)&0xffffff);
 z.s[0]=(id>>25)&511; z.s[1]=(id>>16)&511;
 z.h[0]=((id>>13)&7)*2+1; z.h[1]=((id>>10)&7)*2+1;
 z.p[0]=(id>>5)&31;z.p[1]=id&31;
 return z;
}
#ifndef DYNA_LIB
int main(){
 setup();initGreedy();
 int n;cin>>capWidth>>depth>>style>>n>>mode;
 unordered_map<U,int> policy;
 for(int e=0;e<n;e++){
  int x,y,a0,a1;cin>>x>>y>>ownRole>>seed>>a0>>a1;gen.seed(seed);
  State z{0,{(uint16_t)x,(uint16_t)y},{1,1},{23,23}};
  int score=0,searches=0; string moves;
  vector<pair<U,string>> traces;
  for(int t=0;t<400;t++){
   if(z.items>=0x1000000u)break;
   U id=sid(z); auto known=policy.find(id);
   int a;
   if(t==0)a=a0;
   else if(known!=policy.end()&&known->second>=0)a=known->second;
   else{
    fillGain=.158f+randf()*.05f;cookGain=.096f+randf()*.13f;
    distGain=.008f+randf()*.009f;stockGain=.045f+randf()*.06f;
    plateGain=.125f+randf()*.07f;
    auto path=plan(z,capWidth,depth);searches++;
    State f=z;string line;
    for(int p=0;p<(int)path.size();p++){
     int b=intent(f);
     auto v=sid(f);
     if(p+25<(int)path.size())policy.emplace(v,path[p]);
     dyn(f,path[p],b<0?4:b);
     line+=char('0'+path[p]);
    }
    if(!line.empty())traces.emplace_back(id,line);
    a=path.empty()?4:path[0];
    policy[id]=a;
   }
   int b=intent(z);
   if(randf()<(style==0?.05f:style==1?.035f:.025f))b=gen()%5;
   else if(b<0)b=randf()<(b==-1?.15f:style==2?.1f:.25f)?gen()%5:4;
   score+=dyn(z,a,b);
   moves+=char(48+a);moves+=char(48+b);
  }
  cout<<score<<" "<<searches<<" "<<moves<<" "<<traces.size()<<"\n";
  for(const auto&v:traces)cout<<v.first<<" "<<v.second<<"\n";
 }
}

#endif
