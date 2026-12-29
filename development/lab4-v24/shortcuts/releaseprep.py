from pathlib import Path
import shutil
R=Path('release')
for name in ['shortcuts24.npz','baseline7.log','baseline9.log']:
    shutil.copyfile(name,R/name)
src=['good7','start7_2OO2','start7_1BO3','start7_1OB1','start7_1OB3','start7_1OO3','start7_1OO4','start7_2BO1','start7_2BO2','start7_2BO3','start7_2BO4','start7_2BO5','start7_2OB3','new9','right9']
(R/'events24.txt').write_text(''.join(s+' '+Path(s+'.txt').read_text().splitlines()[-1].strip()+'\n'for s in src))
p=Path('delay.hpp').read_text()
p=p.replace('K,NS,NC;', 'K,NS;')
p=p.replace('if(geo.size()>=70000)', 'if(geo.size()>=65535)')
p=p.replace('int n=e;','').replace('a=b;n=u;','a=b;')
p=p.replace('int W,H,m,N,K,NS;', '''// Floor cells are numbered independently of their offsets in the grid.
// At most 32 cells and 31 station-facing poses are needed on either map.
int W,H,m,N,K,NS;''')
p=p.replace('struct Geom{','''// The most recent interaction anchors one cook at station pose a.
// The bitsets retain all possible cells and station poses of the partner,
// plus the poses with which that partner could interact on the same tick.
struct Geom{''')
p=p.replace('int expandGeometry(int key){','''// Compute exact collision-free projections for every interaction delay
// up to one cooking interval plus two movement ticks.
int expandGeometry(int key){''')
(R/'reachable24.hpp').write_text('\n'.join(s.rstrip()for s in p.splitlines())+'\n')
p=Path('opening.cpp').read_text().replace('"delay.hpp"','"reachable24.hpp"')
p=p.replace('if(fac[j]!=firstThing)continue;',"if(firstThing!='*'&&fac[j]!=firstThing)continue;")
p=p.replace('s.ori=initialChef;s.opening=1;buckets[1].push_back({s,0,uint8_t(j),-1});', '''for(int o=1;o<=2;o++){
            if(initialChef&&o!=initialChef)continue;
            s.ori=o;
            s.opening=secondThing!='*';
            buckets[1].push_back({s,0,uint8_t(j),-1});
        }''')
p=p.replace('int earliest=dt;','').replace('static inline int held(int h,int v){return h==v;}','')
p=p.replace('int hmode=0;', '').replace('int last;', '')
p=p.replace('if(ori==1||hmode==2)a=g.pos[k];','if(ori==1)a=g.pos[k];').replace('else if(!ori&&hmode==0)ori=2;','')
p=p.replace('beam','delayWindow')
p=p.replace('mode=atoi(argv[3]);hmode=atoi(argv[4]);out.open(argv[5]);','mode=atoi(argv[3]);out.open(argv[4]);')
p=p.replace('if(argc>=7)delayWindow=atoi(argv[6]);','delayWindow=atoi(argv[5]);')
p=p.replace('initialChef=atoi(argv[7]);firstThing=argv[8][0];secondThing=argv[8][1];ahead=atoi(argv[9]);report();run();note(HORIZ);','''initialChef=atoi(argv[6]);firstThing=argv[7][0];secondThing=argv[7][1];ahead=atoi(argv[8]);
    report();run();note(HORIZ);''')
p=p.replace('    init();','    if(argc!=9)return 1;\n    init();')
p=p[:p.index('       if(mode==0){')]+p[p.index('       if(mode==2){'):]
p=p[:p.index('       if(mode==3&&h==1)return false;')]+'''    }
    return false;
}
'''+p[p.index('U takeMask'):]
p=p.replace('        if(h==2&&mode>=3&&r==41)return sale?(x!=4):true;','')
p=p.replace('struct St{','''// A state is observed immediately after an interaction. The latest cook
// has inventory a. Inventory b and the geometry's pose sets describe the
// other cook. ori is one plus the physical index of the latest cook.
struct St{''')
p=p.replace('struct Doms{','''// Process non-decreasing times. A previously reached state dominates if
// its delivery count is at least as large and neither pot is ready later.
// The hash distinguishes individual pot filling levels before cooking.
struct Doms{''')
p=p.replace('static inline bool OK','''// Restrict the offline search to selected transfer directions. The
// exported routes are witnesses of feasibility, not an optimality proof.
static inline bool OK''')
p=p.replace('void expand(int path,St z,int t){','''// Schedule the next interaction in either physical role. The orientation
// rule below preserves the simulator's ordering at a shared station.
void expand(int path,St z,int t){''')
p=p.replace('            EVERY(tt,all){','            EVERY(tt,all){')
u=p.index('            dt=tt;')
v=p.index('\n            }\n        }\n    }\n}',u)
p=p[:u]+'\n'.join('    '+q for q in p[u:v].splitlines())+p[v:]
(R/'schedule24.cpp').write_text('\n'.join(s.rstrip()for s in p.splitlines())+'\n')

