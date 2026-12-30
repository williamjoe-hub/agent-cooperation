"""Compile a version of V25 event DP with a shared shelf bank and dynamic release-time reduction."""
from pathlib import Path
src=Path(__file__).resolve().parents[3]/'lab4-v25/self'
base=(src/'gate.hpp').read_text(encoding='utf8')
base=base.replace('constexpr int MAXS=10;','constexpr int MAXS=25;')
base=base.replace(' int S=0,numberPots=0;',r'''
 int S=0,numberPots=0;
 struct Bank {
   U word=0;
   int counts[4]={},occupation=0,optional=0,value=0;
   int step[MAXS][4];
   vector<int> dest[10];
 };
 vector<Bank> bank;
 int primary=25,extras=3,maxStore[4]={},held=5;
 int travel[WIDTH][WIDTH]={},walk[WIDTH][2][2]={};
 struct Rest {int lower[4][2];};
 vector<Rest> rests;
 static int opt(const char*name,int def){
    char*s=getenv(name);return s?atoi(s):def;
 }
 bool valid(U bits){
   int kind[4]={}; int n=0,e=0;
   for(U s=bits;s;s&=s-1){
     int j=first(s)/2; int h=(s>>(2*j))&3;
     s|=(U(1)<<(2*j)); s&=~(U(2)<<(2*j));
     n++;e+=(j>=primary);kind[h]++;
   }
   return n<=ownedLimit&&e<=extras&&kind[1]<=maxStore[1]&&kind[2]<=maxStore[2]&&kind[3]<=maxStore[3];
 }
 void form(){
   primary=opt("BANK_CORE",25);extras=opt("BANK_FREE",3);
   maxStore[1]=opt("BANK_FOOD",3);maxStore[2]=opt("BANK_DISH",3);maxStore[3]=opt("BANK_MEAL",3);
   held=opt("BANK_HELD",5);
   unordered_map<U,int> ids;
   ids.emplace(U(0),0);bank.emplace_back();
   for(int i=0;i<int(bank.size());i++){
      Bank tmp;
      U w=tmp.word=bank[i].word;
      for(int j=0;j<S;j++){
        int h=(w>>(j*2))&3;
        if(h){
           tmp.occupation++;tmp.optional+=j>=primary;tmp.counts[h]++;
           tmp.value+=(h==3?23:0)+2*stages[j][h];
        }
        for(int x=0;x<=3;x++){
          tmp.step[j][x]=-1;
          if((!x&&!h)||(x&&h)||(x&&!stages[j][x]))continue;
          U b=w^(U(h+x)<<(2*j));
          if(!valid(b))continue;
          auto it=ids.emplace(b,int(bank.size()));
          if(it.second){
             if(bank.size()>=200000)throw runtime_error("bank capacity");
             bank.emplace_back();bank.back().word=b;
          }
          tmp.step[j][x]=it.first->second;
        }
      }
      for(int a=0;a<=9;a++)for(int y:dest[a]){
          if(at[y]>=5){
             int j=at[y]-5,h=(w>>(2*j))&3;
             if(tmp.step[j][item(a)]<0)continue;
             if(!a&&!(take[y]&(1<<h)))continue;
          }
          tmp.dest[a].push_back(y);
      }
      bank[i]=move(tmp);
   }
   cerr<<"bank "<<bank.size()<<" max "<<ownedLimit<<" core "<<primary<<" extra "<<extras<<" held "<<held<<"\n";
   for(int i=0;i<P;i++)for(int j=0;j<P;j++)travel[i][j]=(i==j?0:90);
   for(int i=0;i<P;i++)for(auto e:moves[i])travel[i][e.pos]=min(travel[i][e.pos],1);
   for(int k=0;k<P;k++)for(int i=0;i<P;i++)for(int j=0;j<P;j++)
      travel[i][j]=min(travel[i][j],travel[i][k]+travel[k][j]);
   for(int s=0;s<P;s++)for(int p=0;p<2;p++){
      int first=99,direct=99;
      for(int y=0;y<F;y++)if(at[y]==p+3){
         direct=min(direct,1+travel[s][y]);
         for(int t=0;t<F;t++)if(at[t]==1||(at[t]>=5&&(take[t]&4)))
            first=min(first,2+travel[s][t]+travel[t][y]);
      }
      walk[s][p][0]=first;walk[s][p][1]=min(first,direct);
   }
 }
 inline void normalize(Code&z){
    if(z.v>20&&z.w>20)return;
    while(rests.size()<=V(z.frame)){
       auto k=frames[rests.size()].key;Rest r;
       for(int m=0;m<4;m++)for(int p=0;p<2;p++){
          int bound=walk[k.x][p][m&1];
          for(U s=k.post;s;s&=s-1)bound=min(bound,walk[first(s)][p][m>>1]);
          for(U s=k.pre;s;s&=s-1)bound=min(bound,walk[first(s)][p][m>>1]-1);
          r.lower[m][p]=bound;
       }
       rests.push_back(r);
    }
    auto d=rests[z.frame].lower[(item(z.a)==2)+2*(item(z.b)==2)];
    if(z.v<=20&&z.v<=d[0])z.v=0;
    if(z.w<=20&&z.w<=d[1])z.w=0;
 }
''')
base=base.replace('   roots.push_back',r'''   if(shelves&&opt("BANK_RAW",0)){
      int match=-1;
      for(int j=0;j<int(bank.size());j++)if(bank[j].word==shelves){match=j;break;}
      if(match<0)throw runtime_error("unavailable initial stock");
      shelves=match;
   }
   roots.push_back''')
base=base.replace('  int n;f>>n;','  form();\n  int n;f>>n;')
q=base.index('  V s=z.shelves;')
r=base.index(' struct Tentative',q)
base=base[:q]+'''  return q+bank[z.shelves].value;
 }
'''+base[r:]
base=base.replace('if(u.shelves==z.shelves || u.shelves<z.shelves)','if(bank[u.shelves].occupation<=bank[z.shelves].occupation)')
q=base.index('  int food=(lh')
r=base.index('  int heat=',q)
base=base[:q]+r'''
  const auto&stk=bank[z.shelves];
  int food=(lh==1)+(rh==1)+stk.counts[1],plates=(lh==2)+(rh==2)+stk.counts[2];
  int occupied=stk.occupation;
'''+base[r:]
base=base.replace('   for(int y:dest[a]){','   for(int y:stk.dest[a]){')
base=base.replace('    V pile=z.shelves;',r'''    V pile=z.shelves;
    if(s<=1&&occupied+(b!=0)>=held)continue;
''')
q=base.index('     int j=s-5,off=2*j;')
r=base.index('    bool noB=',q)
base=base[:q]+r'''
     int j=s-5;
     pile=stk.step[j][h];
     if(!h){
       int stored=(stk.word>>(2*j))&3;
       hold=stored+3*stages[j][stored];
     }
    }
'''+base[r:]
q=base.index('    bool noB=')
r=base.index('    visits(',q)
base=base[:q]+base[r:]
q=base.index('     if(noB)')
r=base.index('    });',q)
base=base[:q]+'''     Code next{q,hold,b,u,v,pile};
     normalize(next);collect(next,d,reward,f);
'''+base[r:]
base=base.replace('limitMB(970);','limitMB(1780);')
base=base.replace('  vector<V>().swap(index.table);','  vector<V>().swap(index.table);\n  vector<Rest>().swap(rests);\n  vector<Bank>().swap(bank);')
base=base.replace(' vector<vector<uint16_t>> eta;',r'''
 vector<vector<uint16_t>> eta;
 vector<vector<uint8_t>> routes;
 bool capture=false;
''')
q=base.index('  eta.emplace_back(2*n,0);')
r=base.index(' string path(int start',q)
base=base[:q]+r'''
  capture=opt("BANK_PATH",1)!=0;
  vector<uint16_t> a(2*n,0), b(2*n,INF);
  routes.emplace_back();eta.emplace_back(2*roots.size(),0);
  for(int remaining=1;remaining<=cap;remaining++){
   if(memMB()+2*n/1048576>1930)throw runtime_error("dp memory guard");
   routes.emplace_back(capture?2*n:0);
   auto cur=b.data(),prev=a.data();auto route=routes.back().data();
   int peak=INF;
   for(V i:seq){
    int left=INF,right=INF,li=0,ri=0;
    for(V j=ptr[i];j<ptr[i+1];j++){
     V e=edges[j];int duration=Arc::d(e);
     auto tail=(Arc::reward(e)?prev:cur)+(Arc::to(e)<<1);
     int r=Arc::flip(e);
     if(duration+tail[r]<left){left=duration+tail[r];li=j-ptr[i];}
     if(duration&&duration+tail[1-r]<right){right=duration+tail[1-r];ri=j-ptr[i];}
    }
    cur[2*i]=left;cur[2*i+1]=right;
    if(capture){
       if((li|ri)>255)throw runtime_error("arc degree");
       route[2*i]=li;route[2*i+1]=ri;
    }
    peak=min(peak,min(left,right));
   }
   eta.emplace_back(2*roots.size(),INF);
   for(V i=0;i<roots.size();i++)for(int d=0;d<2;d++)eta.back()[2*i+d]=cur[2*origin[i]+d];
   if(remaining%4==0||remaining==cap)
    cerr<<"n "<<remaining<<" min "<<peak<<" elapsed "<<now()<<" private "<<memMB()<<"\n";
   swap(a,b);
   if(peak>420)break;
  }
 }
'''+base[r:]
q=base.index('   int expected=eta')
r=base.index('    trace.push_back',q)
base=base[:q]+'''   bool good=false;
   {
    V e=edges[ptr[i]+routes[n][2*i+r]],k=Arc::to(e);
    int d=Arc::d(e),flip=Arc::flip(e);
'''+base[r:]
base=base.replace('n-=Arc::reward(e);good=true;break;','n-=Arc::reward(e);good=true;')
base=base.replace('int j=origin[i],target=', 'int j=i,target=').replace('if(due<=h+tolerance){','if(capture&&due<=h+tolerance){').replace('path(j,0,goal)','path(origin[i],0,goal)')
Path('bank30.hpp').write_text(base,encoding='ascii')
main=(src/'gate25.cpp').read_text(encoding='utf8').replace('"gate.hpp"','"bank30.hpp"').replace('min(54000000,n*10)','min(141000000,n*11)')
Path('bank30.cpp').write_text(main,encoding='ascii')
