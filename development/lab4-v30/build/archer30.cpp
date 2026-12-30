// Offline labels for choosing transfer counters on unfamiliar geometries.
// Calls the same reachability graph for each proposal, on fixed opening poses.
#include <sstream>
#include "bank30.hpp"
struct Zero:std::streambuf{int overflow(int c)override{return c;}};
extern "C" __declspec(dllexport) int archer(const char *input,int cap,int n,int depth,int gap,int *out,int*stats){
 static Zero sink;
 auto *saved=std::cerr.rdbuf(&sink);
 int status=0;
 auto g=make_unique<StateGraph>();
 try{
  istringstream reader(input);
  g->read(reader);g->gap=gap;
  if(g->roots.size()!=unsigned(n))throw runtime_error("roots");
  g->init(cap,min(110000000,cap*12));
  g->build();g->prepare();g->cost(depth);
  for(int i=0;i<n;i++)for(int q=0;q<=depth;q++){
    out[i*(depth+1)+q]=q<int(g->eta.size())?g->eta[q][2*i]:9999;
  }
 }catch(overflow_error const&e){status=1;}
 catch(exception const&e){status=2;}
 stats[0]=g->index.size();stats[1]=int(g->edges.size());
 stats[2]=int(g->frames.size());stats[3]=memMB();
 std::cerr.rdbuf(saved);return status;
}
