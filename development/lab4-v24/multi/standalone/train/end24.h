// Finite-window terminal optimizer. Dynamic decisions are retained only on
// visited states that materially improve expected deliveries before the cutoff.
void finish24(int H){
 int n=states.size();vector<int>head(n+1);
 vector<Arc>arcs;arcs.reserve(size_t(n)*5);
 vector<float>v(n),next(n);
 for(int i=1;i<n;i++){
  Node24&u=states[i];State z=state24(u.key);
  int moves[6],nm=actions24(z,moves);head[i]=arcs.size();
  for(int l=0;l<nm;l++){
   int a=moves[l];Arc arc={};float drop=0;
   for(int b=0;b<6;b++){
    float p=u.prob[b];if(p<.00001f)continue;
    State y=z;int reward=dyn(y,a,b);arc.child[b]=find24(y);arc.offset+=p*reward;
    if(!arc.child[b])drop+=p;
   }
   if(drop>.64f&&arc.offset<.2f)continue;
   arc.child[0]|=a<<24;
   arcs.push_back(arc);
  }
 }
 head[n]=arcs.size();
 vector<unsigned char>opt((H+1)*n);
 cout<<" end "<<H<<" "<<n<<" states "<<arcs.size()<<" arcs memory "<<(arcs.capacity()*sizeof(Arc)+states.capacity()*sizeof(Node24)+sizeof(box)+(13+H)*n)/1048576<<"MiB"<<endl;
 for(int t=1;t<=H;t++){
  for(int i=1;i<n;i++){
   auto&u=states[i];float best=0,prior=-.2f;int act=u.act;
   const float*p=u.prob;
   for(int j=head[i];j<head[i+1];j++){
    auto y=arcs[j].child;
    float q=arcs[j].offset+((v[y[0]&0xffffff]*p[0]+v[y[1]]*p[1])+(v[y[2]]*p[2]+v[y[3]]*p[3])+(v[y[4]]*p[4]+v[y[5]]*p[5]));
    int a=y[0]>>24;
    if(u.act==a)prior=q;
    if(q>best)best=q,act=a;
   }
   if(best<prior+.0025f)act=u.act;
   opt[t*n+i]=act>=0?act:7;next[i]=best;
  }
  next[0]=max(0.f,rate*(t-44)-.31f);
  v.swap(next);
 }
 head.clear();head.shrink_to_fit();arcs.clear();arcs.shrink_to_fit();
 vector<unsigned char>live((H+1)*n);
 int points=0,complete=0;
 for(int episode=0;episode<58000;episode++){
  int id=episode%5==0&&!anchor.empty()?anchor[gen()%anchor.size()]:startId[gen()%startId.size()];
  if(episode>10000&&episode%3==2){for(int j=0;j<32;j++){id=1+gen()%(n-1);if(states[id].visits)break;}}
  int duration=episode<15000?400:H+18+gen()%90;
  State z=state24(states[id].key);int count=0;
  for(int t=duration;t>=1;t--){
   if(!id)break;auto&u=states[id];
   int a=u.act;
   if(t<=H){
    int cur=t*n+id;int alt=opt[cur];
    if(alt!=7&&alt!=a&&z.items<0x800000){if(live[cur]<255)live[cur]++;a=alt;}
   }
   if(a<0)break;
   if(episode>18000&&randf()<.021f)a=gen()%5;
   float v=randf();int b=0;while(b<5&&v>u.prob[b])v-=u.prob[b++];
   count+=dyn(z,a,b);id=find24(z);
   if(t==1&&episode<15000)complete++,points+=count;
  }
 }
 vector<Record24>out;
 for(int j=1;j<n;j++)for(int t=1;t<=H;t++){
   int cur=t*n+j;
   if(live[cur]&&opt[cur]<6)out.push_back({states[j].key|(U(t)<<57),opt[cur],live[cur]});
 }
 sort(out.begin(),out.end(),[](auto&a,auto&b){return a.key<b.key;});
 ofstream f(result+".end",ios::binary);f.write((char*)out.data(),out.size()*sizeof(Record24));
 cout<<"terminal "<<out.size()<<" complete "<<complete<<" mean "<<float(points)/max(1,complete)<<endl;
}

