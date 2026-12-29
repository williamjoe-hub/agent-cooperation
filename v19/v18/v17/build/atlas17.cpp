// Learn an empirical stochastic transition model from teammate interaction.
// Back up a distribution over partner moves rather than assuming the mode.
// Only action margins, current observations and actor weights are exported.
#include "trunk17.h"
#include <algorithm>
#include <iomanip>
struct Entry17{
 State z;
 int count[6]={};
 int n=0;
 int action=-1;
 float value=0,prior=0,margin=0;
};
struct Arc{int id;float weight;};
struct Pick{int offset,end,a;float c;};
struct PolicyRow{U key;uint8_t move,margin,seen,other;int spare;};
unordered_map<U,int> lookup;
vector<Entry17> states;
vector<Pick> picks;
vector<Arc> arcs;
vector<int> offset;
int style17,cap17;
int ensure17(const State&z){
 if(z.items>=0x1000000u)return -1;
 U key=code(z);
 auto it=lookup.find(key);
 if(it!=lookup.end())return it->second;
 if(states.size()>=cap17)return -1;
 int i=states.size();
 states.push_back(Entry17{z});lookup[key]=i;
 return i;
}
float potential17(const State&z){
 float v=shapeValue(z);
 for(uint32_t it=z.items;it;it>>=8)v+=(it&128)?.045f:.065f;
 return v;
}
int sample17(bool play,bool exploit){
 auto st=starts[gen()%starts.size()];
 State z{0,{(uint16_t)st.first,(uint16_t)st.second},{1,1},{23,23}};
 ownRole=gen()%2;Population partner;
 partner.start(-1);
 if(style17==2)partner.which=2+gen()%countpg;

 if(style17==2){partner.tau=.74f+.5f*randf();partner.jitter=.04f*randf();}
 if(style17==1)partner.which=1;
 if(style17==0){partner.which=0;partner.jitter=.04f;}
 Memory r;Row x;Trace tr;
 int score=0;
 for(int t=0;t<400;t++){
   x.build(z,r,t);
   tr.compute(x);
   int a=tr.sample(play||randf()<.50f);
   int b=partner.act(z,t);
   int idx=-1;
   if(!play)idx=ensure17(z);
   else if(z.items<0x1000000u){
     auto it=lookup.find(code(z));if(it!=lookup.end())idx=it->second;
   }
   if(idx>=0){
     auto&e=states[idx];
     if(!play){e.n++;e.count[b]++;}
     if(exploit&&e.action!=-1&&r.stall<4&&(play||randf()<.94f))a=e.action;
   }
   State old=z;
   score+=dyn(z,a,b);r.update(old,z,a);
 }
 return score;
}
void solve17(int rounds,float mean){
 int n=states.size();
 offset.resize(n+1);picks.clear();arcs.clear();
 float gamma=.987f;
 ownRole=0;
 for(int i=0;i<n;i++){
    Entry17&e=states[i];State z=e.z;
    e.prior=potential17(z);
    if(!e.margin)e.value=e.prior;
    float prob[6]={};
    if(style17==0){
      for(style=0;style<3;style++){
         int b=intent(z);
         float u=b<0?(b==-1?.15f:style==2?.10f:.25f):0;
         float eps=.04f+.96f*u;
         prob[b<0?4:b]+=(1-eps)/3;
         for(int j=0;j<5;j++)prob[j]+=eps/15.f;
      }
    }else{
      for(int j=0;j<6;j++)prob[j]=(e.count[j]+.004f)/(e.n+.024f);
    }
    int act[6],cnt=avail(z,act);
    offset[i]=picks.size();
    for(int j=0;j<cnt;j++){
       int a=act[j];
       Pick edge{int(arcs.size()),0,a,0};
       float mass=0;
       for(int b=0;b<6;b++)if(prob[b]>.003f){
         State u=z;int served=dyn(u,a,b);
         auto it=lookup.find(code(u));
         if(u.items>=0x1000000u||it==lookup.end()){
             edge.c+=prob[b]*(served+gamma*(potential17(u)-.126f));
         }else{
             mass+=prob[b];
             edge.c+=prob[b]*served;
             int k=it->second;
             if(arcs.size()>edge.offset&&arcs.back().id==k)arcs.back().weight+=gamma*prob[b];
             else arcs.push_back({k,gamma*prob[b]});
         }
       }
       if(mass<.27f){arcs.resize(edge.offset);continue;}
       edge.end=arcs.size();edge.c-=mean;
       picks.push_back(edge);
    }
 }
 offset[n]=picks.size();
 vector<float> v(n),w(n);
 for(int i=0;i<n;i++)v[i]=states[i].value;
 for(int k=0;k<rounds;k++){
   for(int i=0;i<n;i++){
     float best=-100.f,runner=-100.f;int action=-1;
     for(int j=offset[i];j<offset[i+1];j++){
       auto&p=picks[j];
       float s=p.c;
       for(int l=p.offset;l<p.end;l++)s+=arcs[l].weight*v[arcs[l].id];
       if(s>best){runner=best;best=s;action=p.a;}else runner=max(runner,s);
     }
     auto&e=states[i];
     if(action<0)best=e.prior-.126f;
     if(k==rounds-1){e.margin=min(.25f,best-runner);e.action=action;}
     w[i]=best;
   }
   v.swap(w);
 }
 for(int i=0;i<n;i++)states[i].value=v[i];
}
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    string root=argv[1];
    gen.seed(atoi(argv[2]));style17=atoi(argv[3]);cap17=atoi(argv[4]);
    int episodes=atoi(argv[5]),n;cin>>n;assert(n==1);clearBoard();prepare();
    cin>>peers;for(int i=0;i<peers;i++)bank[i].load(cin);
    group_id=style17==0?0:style17==2?2:3;
    if(style17==2)readpg(argv[7]);
    ifstream w(argv[6],ios::binary);
    w.read((char*)&net.a,sizeof(net.a));w.read((char*)&net.b,sizeof(net.b));
    for(auto &row:net.c.w)w.read((char*)row,8*sizeof(float));
    w.read((char*)net.c.b,8*sizeof(float));assert(w.good());
    states.reserve(cap17);lookup.reserve(cap17);
    auto ti=steady_clock::now();
    for(int pass=0;pass<4;pass++){
        int score=0;
        for(int i=0;i<episodes;i++)score+=sample17(false,pass>0);
        float mean=score/(400.f*episodes);
        solve17(pass?48:90,mean*.94f);
        auto rng=gen;int old=0,now=0;
        for(int i=0;i<180;i++)old+=sample17(true,false);
        gen=rng;for(int i=0;i<180;i++)now+=sample17(true,true);
        cout<<pass<<" "<<(pass+1)*episodes*400<<" "<<score/float(episodes)<<" "<<states.size()<<" "<<picks.size()<<" "<<old/180.f<<" "<<now/180.f<<" "<<duration<float>(steady_clock::now()-ti).count()<<endl;
    }
    ofstream f(root,ios::binary);
    for(auto&e:states)if(e.action>=0&&e.n>=1){
       PolicyRow row{code(e.z),uint8_t(e.action),uint8_t(min(255,int(e.margin*1000+.5f))),uint8_t(min(255,e.n)),0,0};
       f.write((char*)&row,sizeof(row));
    }
}

