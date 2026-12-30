#include "stock30.hpp"
int main(int argc,char**argv){
 SetPriorityClass(GetCurrentProcess(),BELOW_NORMAL_PRIORITY_CLASS);
 try{
  if(argc<5)throw runtime_error("solve input output nodecap target [tolerance]");
  auto g=make_unique<StateGraph>();now();
  ifstream f(argv[1]);if(!f)throw runtime_error("input");
  g->read(f);g->gap=argc>6?atoi(argv[6]):4;
  int n=atoi(argv[3]);g->init(n,min(141000000,n*10));
  try{g->build();}catch(overflow_error const&e){
   cerr<<"cut "<<g->index.size()<<" "<<g->edges.size()<<" t "<<now()<<" mem "<<memMB()<<"\n";throw;
  }
  g->prepare();
  g->cost(atoi(argv[4]));
  ofstream out(argv[2]);
  g->report(out,argc>5?atoi(argv[5]):10);
 }catch(exception const&e){cerr<<e.what()<<"\n";return 2;}
 return 0;
}

