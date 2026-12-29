from pathlib import Path
s=Path('act/port26.cpp').read_text().replace('#include "partner.h"','''#include "partner.h"
extern "C" int expert26(int k,int j,int t,int s,int q,int h,int g,int p,int r,const uint8_t*stock,float u,float noise);''')
s=s[:s.index('    int partner(')]+'''    int partner(const World&z,int j,int t,int k){
        return expert26((k-1)%18,j,t,z.pose[j^1],z.pose[j],z.hand[j^1],z.hand[j],z.stage[0],z.stage[1],z.stock,rand25(),k<=18?0.f:.035f);
    }
};
EXEC25(NIN,80,48,NA,16,Canto)
'''
Path('act/bc26.cpp').write_text(s)
s=Path('porttrain26.py').read_text()
s=s.replace('    dll=lib(cfg.method)','''    dll=lib(cfg.method)
    dll.openactors26()
''')
s=s.replace("g.integers(1,9,size=r.sum()","g.integers(1,37,size=r.sum()")
s=s.replace("np.arange(n,dtype='i')%6+1","np.arange(n,dtype='i')%18+1")
s=s.replace("W/'porttrain26.py'","W/'bcfit26.py',ACT/'legacy26.cpp',W.parents[1]/'lab4-v24/multi/fit2.text',W.parents[1]/'lab4-v24/multi/fit2.bin'")
Path('bcfit26.py').write_text(s)

