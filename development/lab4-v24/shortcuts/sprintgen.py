from pathlib import Path
p=Path('delay.cpp').read_text().replace('unordered_map<L,Doms,LH> states;','#include "fastmap.h"\nint shelfMode=0, limit=2, method=0;')
p=p.replace('auto e=states.find(sign(v));\n            if(e!=states.end()&&e->second.prune(dom(v,nt),false))continue;', 'if(prune(sign(v),dom(v,nt),false))continue;')
p=p.replace('if(states[sign(z)].prune(dom(z,t),true))continue;','here=t;\n            if(prune(sign(z),dom(z,t),true))continue;')
p=p.replace('states.size()','used').replace('used>1850000','used>=3300000||rest.size()>16000000')
p=p.replace('hist.push_back({e.parent,uint16_t(t),e.p,e.j});','if(method)hist.push_back({e.parent,uint16_t(t),e.p,e.j});')
p=p.replace('highest=z.sc;save(t,path,z);note(t);','highest=z.sc;if(method)save(t,path,z);out<<"";cout<<int(z.sc)<<"@"<<t<<" "<<flush;note(t);')
p=p.replace('<<accepted<<" pushed "', '<<accepted<<" side "<<rest.size()<<" pushed "')
p=p.replace('report();run();note(HORIZ);','shelfMode=atoi(argv[7]);limit=atoi(argv[8]);method=atoi(argv[9]);report();run();note(HORIZ);')
p=p.replace('int c=pose[j]/4,r=site[j];',r'''int c=pose[j]/4,r=site[j];
       if(r!=31&&r!=40&&r!=49)return (shelfMode>>(h-1))&1;
       if(mode>=10){
          if(h==1)return (mode&1)&&(sale?c%9<=4:c%9>=4);
          if(h==2)return (mode&4)||(sale?c%9<4:c%9>=4);
          if(h==3)return (mode&2)?(sale?c%9>=4:c%9>=4):r==31&&(sale?c==22:c==32);
       }''')
p=p.replace('if(h&&item(z,shelf[j]))continue;',r'''if(h&&item(z,shelf[j]))continue;
                if(h&&NS-nstock[z.it][0]>=limit)continue;''')
Path('sprint.cpp').write_text(p)
from make import board
base=board(7)
for i in [3,5,17,2,1,6,27,40]:
    Path(f'shelf{i}.in').write_text(base.replace('2 31 49',f'3 31 49 {i}')+'\n')
