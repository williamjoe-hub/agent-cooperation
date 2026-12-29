// Smooth and extend V6 response values using a lazy Bellman operator.
// This data-only builder requires the original v6 one-step dynamics and valid action mask.
#define DYNA_LIB
#include "dyna.cpp"
struct Row {uint64_t key; float val; unsigned char action; unsigned char spare[3];};
struct Arc {int ind; float served; unsigned char act;};
int main(int argc,char**argv){
 ios::sync_with_stdio(false);cin.tie(nullptr);setup();initGreedy();
 unordered_map<U,int> idx;
 vector<U> ids;
 auto include=[&](const State& z){
    U id=code(z); if(z.items>=0x1000000u)return;
    if(idx.emplace(id,int(ids.size())).second)ids.push_back(id);
 };
 int n,depth,steps;float gamma;
 cin>>n>>depth>>gamma>>steps;
 for(int j=0;j<n;j++){
    U id;string line;
    cin>>style>>id>>line;
    State z=unpack(id);ownRole=id>>60;
    for(char c:line){ include(z); int b=intent(z);dyn(z,c-'0',b<0?4:b);}
    include(z);
 }
 int M=ids.size();
 int side=atoi(argv[2]);style=side;
 cout<<M<<" ";
 // Extend the graph to include short detours that return to known states.
 for(int level=0;level<depth;level++){
   ownRole=level%2;int end=ids.size();
   for(int j=0;j<end;j++){
    State z=unpack(ids[j]);int as[6],n=avail(z,as),b=intent(z);if(b<0)b=4;
    for(int i=0;i<n;i++){
       State p=z;dyn(p,as[i],b);
       if(p.items>=0x1000000u||idx.count(code(p)))continue;
       int bs[6],m=avail(p,bs),c=intent(p);if(c<0)c=4;
       for(int l=0;l<m;l++){
          State u=p;dyn(u,bs[l],c);
          auto v=idx.find(code(u));
          if(v!=idx.end()&&v->second<end){include(p);break;}
       }
    }
   }
   cout<<ids.size()<<" ";
 }
 vector<Row> out;
 const int N=ids.size();
 for(int role=0;role<2;role++){
    ownRole=role;
    vector<int> offset(N+1);
    vector<Arc> E;
    for(int i=0;i<N;i++){
      State z=unpack(ids[i]);
      int as[6],n=avail(z,as),b=intent(z);if(b<0)b=4;
      for(int t=0;t<n;t++){
        int a=as[t];State p=z;int r=dyn(p,a,b);
        auto f=idx.find(code(p));
        if(f!=idx.end()&&f->second!=i)E.push_back({f->second,float(r),(unsigned char)a});
      }
      offset[i+1]=E.size();
    }
    cout<<E.size()<<" ";
    vector<float> V(N,0),W(N);
    for(int h=1;h<=steps;h++){
      for(int i=0;i<N;i++){
        float best=0;
        for(int j=offset[i];j<offset[i+1];j++){
          const Arc &e=E[j];best=max(best,e.served+gamma*V[e.ind]);
        }
        W[i]=V[i]*0.23f+best*0.77f;
      }
      V.swap(W);
    }
    if(argc>=4){
      // A first-order expectation correction: estimate the local cost of the
      // partner deviating from its most likely action at each transition.
      for(int i=0;i<N;i++){
        State z=unpack(ids[i]);
        int u=intent(z);
        float noise=0.2f*(u<0?(u==-1?.175f:.22f):.049f);
        for(int j=offset[i];j<offset[i+1];j++){
           Arc& e=E[j];float base=e.served+gamma*V[e.ind];
           float bias=0;
           for(int other=0;other<5;other++){
              State w=z;int served=dyn(w,e.act,other);
              auto v=idx.find(code(w));
              if(w.items>=0x1000000u||v==idx.end()){bias-=.085f;continue;}
              float delta=served+gamma*V[v->second]-base;
              bias+=max(-.32f,min(.12f,delta));
           }
           e.served+=noise*bias;
        }
      }
      int more=atoi(argv[3]);
      for(int h=1;h<=more;h++){
        for(int i=0;i<N;i++){
          float best=0;
          for(int j=offset[i];j<offset[i+1];j++){
            const Arc &e=E[j];best=max(best,e.served+gamma*V[e.ind]);
          }
          W[i]=V[i]*0.23f+best*0.77f;
        }
        V.swap(W);
      }
    }
    int c=0;
    for(int i=0;i<N;i++){
        float best=.05f;int action=-1;
        for(int j=offset[i];j<offset[i+1];j++){
          const Arc &e=E[j];float q=e.served+gamma*V[e.ind];
          if(q>best){best=q;action=e.act;}
        }
        if(action>=0){out.push_back({ids[i]|(U(role)<<60),best,(unsigned char)action,{0,0,0}});c++;}
    }
    cout<<c<<" ";
 }
 cout<<endl;
 ofstream f(argv[1],ios::binary);
 f.write((char*)out.data(),out.size()*sizeof(Row));
}

