// Offline tabular discounted value learning on a graph of partner-conditioned observations.
#define DYNA_LIB
#include "dyna.cpp"
#include <iomanip>
#include <chrono>
struct Edge {int end,action,served;int secondary[5],count;float noise;};
struct Row {uint64_t key; float val; unsigned char action; unsigned char spare[3];};
int main(int argc,char**argv){
 ios::sync_with_stdio(false);cin.tie(nullptr);
 setup();initGreedy();
 unordered_map<U,int> idx;
 vector<U> ids;
 auto include=[&](const State& z){
    U id=code(z);
    if(z.items>=0x1000000u)return;
    if(idx.emplace(id,int(ids.size())).second)ids.push_back(id);
 };
 int n,limit;float discount;int levels;
 cin>>n>>limit>>discount>>levels;
 for(int j=0;j<n;j++){
    U id;string line;
    cin>>style>>id>>line;
    State z=unpack(id);ownRole=id>>60;
    for(char c:line){
      include(z);
      int b=intent(z);
      dyn(z,c-'0',b<0?4:b);
    }
    include(z);
 }
 // Complete short gaps between adjacent poses, even if that orientation was not
 // observed, using one model step and requiring a successor in the original set.
 int base=ids.size();
 ownRole=style=0;
 if(levels)for(int j=0;j<base;j++){
    State z=unpack(ids[j]);
    int as[6],n=avail(z,as),b=intent(z);if(b<0)b=4;
    for(int i=0;i<n;i++){
       State p=z;int r=dyn(p,as[i],b);
       if(idx.count(code(p))||p.items>=0x1000000u)continue;
       int bs[6],m=avail(p,bs),c=intent(p);if(c<0)c=4;
       for(int l=0;l<m;l++){
          State u=p;dyn(u,bs[l],c);
          auto v=idx.find(code(u));
          if(v!=idx.end()&&v->second<base){include(p);break;}
       }
    }
 }
 cout<<base<<" "<<ids.size()<<" ";
 vector<Row> out;
 const int N=ids.size();
 for(int role=0;role<limit;role++){
    ownRole=role;
    vector<int> offset(N+1);
    vector<Edge> E;
    for(int i=0;i<N;i++){
      State z=unpack(ids[i]);
      int as[6],n=avail(z,as),b=intent(z);if(b<0)b=4;
      for(int t=0;t<n;t++){
        int a=as[t];State p=z;int r=dyn(p,a,b);
        auto f=idx.find(code(p));
        if(f!=idx.end()&&f->second!=i){
          Edge e{f->second,a,r,{0},0,0};
          int u=intent(z);
          e.noise=(u>=0?0.05f:u==-1?.1925f:.28f)*.20f;
          for(int other=0;other<5;other++){
             State w=z;int served=dyn(w,a,other);
             auto v=idx.find(code(w));
             if(v!=idx.end()&&v->second!=e.end&&r==served)
                e.secondary[e.count++]=v->second;
          }
          E.push_back(e);
        }
      }
      offset[i+1]=E.size();
    }
    cout<<E.size()<<" ";
    vector<float> V(N,0),W(N);
    vector<int> A(N,-1);
    for(int h=1;h<=260;h++){
      for(int i=0;i<N;i++){
        float v=0;
        for(int j=offset[i];j<offset[i+1];j++){
          const Edge& e=E[j];
          float main=V[e.end];
          float q=e.served+discount*main;
          // An unmodeled continuation falls back to nominal value. Restrict
          // pessimism for rarely visited states truncated by the sampled graph.
          for(int alt=0;alt<e.count;alt++){
             float delta=V[e.secondary[alt]]-main;
             q+=discount*e.noise*max(-.24f,min(.16f,delta));
          }
          if(q>v){v=q;A[i]=e.action;}
        }
        W[i]=v;
      }
      V.swap(W);
    }
    int c=0;
    for(int i=0;i<N;i++)if(V[i]>.05&&A[i]!=-1){
        out.push_back({ids[i]|(U(role)<<60),V[i],(unsigned char)A[i],{0,0,0}});c++;
    }
    cout<<c<<" ";
 }
 cout<<endl;
 ofstream f(argv[1],ios::binary);
 f.write((char*)out.data(),out.size()*sizeof(Row));
}
