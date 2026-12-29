from pathlib import Path
s=Path('act/partner.h').read_text()
s=s.replace('template<int NX,int NA,int Y,class Policy,class Memory> int playMany(','''static const int16_t*starts26=nullptr;
PUBLIC void histories26(const int16_t*data){starts26=data;}
template<int NX,int NA,int Y,class Policy,class Memory> int playMany(''')
s=s.replace('        while(t<400){','''        if(q>=0&&starts26&&rand25()<.82f){
            const auto hist=starts26+((q*2+i)*8+rg()%8)*400*24;
            int positions[2];positions[i]=hist[0];positions[i^1]=hist[1];
            reset24(positions);m=Memory{};m.initialize(all[0],i);
            int knots[]={12,16,20,20,24,24,30,38,48,60,76,96};
            int select=knots[rg()%12];
            for(;t<select;t++){
                const auto row=hist+24*t;
                World old=all[0];B a[2],events[2][NF];a[i]=B(row[6]);a[i^1]=B(row[7]);
                move24(a,events[0]);
                m.note(old,all[0],i,a[i],t+1);
            }
        }
        while(t<400){''',1)
Path('act/story26.h').write_text(s)
s=Path('act/port26.cpp').read_text().replace('#include "partner.h"','#include "story26.h"')
Path('act/story26.cpp').write_text(s)
s=Path('porttrain26.py').read_text()
s=s.replace("    if group=='port':",'''    if group=='shallow':return warmset+trainlist[7:12]+warmset+indset[::4]
    if group=='deep':return trainlist[:7]*2+trainlist[18:]+indset
    if group=='river':return trainlist[:7]+trainlist[18:]+indset+warmset+trainlist[7:12]
    if group=='port':''')
s=s.replace('    starts=setup(dll,cfg.m,roster)','''    starts=setup(dll,cfg.m,roster)
    source=W/'studies/dev/base'
    logs=np.array([np.load(source/f'9-{peer}.npz')['tr']for peer in roster],dtype=np.int16)
    assert logs.flags.c_contiguous and logs.shape==(len(roster),2,8,400,24)
    dll.histories26.argtypes=[U]
    dll.histories26.restype=None
    dll.histories26(logs.ctypes.data)''')
s=s.replace("ACT/'partner.h'","ACT/'story26.h'").replace("W/'porttrain26.py'","W/'history26.py'")
s=s.replace('np.add.reduceat(y[:,4],first)==400','np.add.reduceat(y[:,4],first)+y[first,1]==400')
Path('history26.py').write_text(s)
p=Path('b26.py')
s=p.read_text()
if 'import branch26'not in s:
    s=s.replace("        if a.tag.startswith('hook-'):","""        if a.tag.startswith('test-'):
            import branch26
            branch26.install(a.tag)
        elif a.tag.startswith('hook-'):""")
    p.write_text(s)
for net,at in [('clove',1500),('dock',1350),('basil',1450)]:
    f=Path('fit')/f'{net}26.npz'
    if not f.exists():f.write_bytes((Path('act')/net/f'net{at}.npz').read_bytes())

