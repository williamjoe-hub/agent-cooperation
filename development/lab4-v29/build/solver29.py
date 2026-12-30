"""Reuse the observable stochastic board dynamics, conditioning the search on actual switching states."""
from common29 import *
import subprocess,argparse,collections
import distill27 as old
old.defaultdict=collections.defaultdict
MATERIAL=OLDB/'rail'
TARGET=BUILD/'rail'
TARGET.mkdir(exist_ok=True)
def generate():
    source=(MATERIAL/'distill27.cpp').read_text()
    def edit(a,b):
        nonlocal source
        assert source.count(a)==1,a[:44]
        source=source.replace(a,b)
    edit('vector<int> baselineTraj;',r'''vector<int> baselineTraj;
vector<pair<int,int>> handoffState;
static int scarcity=0;
static float cutoffLoss=.5f, bias1=.333333333f;
static int tweak=0;
''')
    edit('if(!w)continue;', '''if(modeRule==12)w=k==1?bias1:(1.f-bias1)*.5f;
        if(!w)continue;''')
    edit('inline int sample_rule', 'inline int sample_rule')
    edit('int u=sampleStart(early);',r'''int u=sampleStart(early);
        if(e%5!=1&&!handoffState.empty())u=handoffState[gen()%handoffState.size()].first;''')
    edit('if(!early&&randf()<.016f)a=gen()%5;',r'''if(!early&&randf()<.018f)a=gen()%5;
            if(t<40&&e%13==0&&randf()<.03f)a=gen()%5;''')
    edit('int a=n.best;','int a=n.best;')
    edit('if(d.role>=10){',r'''if(d.step<0){
            bank[j].best=d.role;
            bank[j].hits+=max(1,min(11000,(-d.step)));
            bank[j].count+=3;
            continue;
        }
        if(d.role<2 && (d.step==6 || d.step==10 || d.step==14 || d.step==19 || d.step==26)){
            handoffState.emplace_back(j,d.step);
            bank[j].count+=65;
            bank[j].hits+=d.step==10?350:72;
        }
        if(d.role>=10){''')
    edit('sideFilter=atoi(argv[16]);variant26=atoi(argv[17]);',r'''sideFilter=atoi(argv[16]);variant26=atoi(argv[17]);
    cutoffLoss=atof(argv[18]);bias1=atof(argv[19]);tweak=atoi(argv[20]);''')
    edit('bool early=e%4!=2;', 'bool early=e%4!=2;')
    edit('int group=e%3;', 'int group=(e<min(6000,trials/2))||modeRule>=3||e%3==0?e%3:modeRule;')
    edit('int i=sampleStart(reports||e%5!=1);',r'''int i=sampleStart(reports||e%5!=1);
        if(!reports&&e%5!=1&&!handoffState.empty()){
            auto state=handoffState[gen()%handoffState.size()];
            i=state.first;h=400-state.second;
        }''')
    edit('-.75f-e.r','-cutoffLoss-e.r')
    edit('if(mass>.76f&&e.r<.25f)continue;',r'''if(mass>.76f&&e.r<.25f)continue;
                // Reuse stationary advantages away from the end of the round.
                if(deadline&&tweak&&u.best!=a&&mass>.17f&&e.r<.01f&&u.hits>14)continue;''')
    edit('if(u.hits+u.count==0)continue;',r'''if(u.hits+u.count==0)continue;''')
    edit('float v=logf(1+u.hits+u.count*(phase?.16f:1.f))+.19f*randf();',r'''float v=logf(1+u.hits+u.count*(phase?.21f:1.15f))+.185f*randf();''')
    edit('float q=w.priority-(chosen?.16f:.79f)+logf(p)*(chosen?.32f:.55f)+.71f*(evaluate(z)+r-now);',
         '''float q=w.priority-(chosen?.095f:.65f)+logf(p)*(chosen?.24f:.55f)+.72f*(evaluate(z)+r-now);
                if(chosen&&p<.1f&&phase)q+=.45f;''')
    edit('sampleOccupancy(pass==phases?12500:6000,min(budget,target+budget/35),true);',
         '''sampleOccupancy(pass==phases?15000:11200,min(budget,target+budget/40),true);''')
    edit('u.z.items<65536u','u.z.items<65536u')
    # With three items the board code spans 58 bits. No timed encoding is allowed in this case.
    (TARGET/'solve29.cpp').write_text(source,encoding='utf8')
def extras(m,a):
    result=[];record=[]
    names=['entire','broth','stew0','stew1','stew2'] if m in (7,9)else ['broth','stew0','stew1','stew2']
    if a.kind<3:names=['broth','stew'+str(a.kind)]
    if a.parent:names.extend(a.parent.split(','))
    for tag in names:
        f=(TARGET if (TARGET/tag/f'm{m}.npz').exists()else MATERIAL)/tag/f'm{m}.npz'
        if not f.is_file():continue
        with np.load(f,allow_pickle=False)as pack:
            cnt=pack['count'];key=pack['keys'];act=pack['actions']
            use=(key<(1<<50))&(cnt>=a.minimum)
            if not np.any(use):continue
            x=np.empty(int(use.sum()),'u8,i4,i4')
            x['f0']=key[use]
            # Input beyond the first two item bytes is not used in this warm start.
            importance=cnt[use]**.69*(.76 if tag in ('entire','broth')else .94)
            x['f1']=-np.clip(importance,1,8200).astype('i')
            x['f2']=act[use]
            result.append(x);record.append((str(f.relative_to(TOP)),sha(f)))
    arr,origin=old.collect(m,a)
    result.append(arr.view('u8,i4,i4'))
    record.extend(origin)
    return np.concatenate(result),record

def run(a,m):
    folder=TARGET/a.name;folder.mkdir(exist_ok=True)
    target=folder/f'm{m}'
    inputs,ids=extras(m,a)
    scale=[12,15,15,21.7,13.2,10.8,13.8,12.22,9.1,10.6][m]
    args=['solve29.exe',str(target.relative_to(TARGET)),a.cap,a.kind,a.items,a.flags,a.gamma,a.fine,scale*a.rate,a.beam,a.width,a.duration,a.depth,a.phases,a.role,a.trials,a.side,0,a.loss,a.bias,a.tweak]
    desc=dict(source=memo([Path(__file__),MATERIAL/'distill27.cpp',TARGET/'solve29.exe',TARGET/'solve29.cpp',D26/'rail/counter24.cpp',D26/'rail/search.cpp']),args=args,inputs=ids,board=inbytes(old.board(m)))
    if target.with_suffix('.json').exists():
        z=read(target.with_suffix('.json'))
        assert z['setup']==json.loads(json.dumps(desc)) and z['digest']==sha(target.with_suffix('.npz'))
        return
    budget(a.guard+int(a.cap/2080))
    inputs.tofile(target.with_suffix('.init'))
    print('begin',a.name,m,'states',len(inputs),'cap',a.cap,flush=True)
    with target.with_suffix('.log').open('wb')as log:
        subprocess.run([str(TARGET/args[0]),*map(str,args[1:])],cwd=TARGET,check=True,input=old.board(m),stdout=log,stderr=subprocess.STDOUT)
    raw=np.fromfile(target.with_suffix('.raw'),'u8,i4,i4')
    assert np.all(raw['f0'][1:]>raw['f0'][:-1]) and int(raw['f1'].min())>=0 and int(raw['f1'].max())<=5
    np.savez_compressed(target.with_suffix('.npz'),keys=raw['f0'],actions=raw['f1'].astype('u1'),count=raw['f2'])
    lines=target.with_suffix('.log').read_text().splitlines()
    save(target.with_suffix('.json'),dict(setup=desc,digest=sha(target.with_suffix('.npz')),rows=len(raw),log=lines))
    print(a.name,m,' '.join(lines[-4:]),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='generate':generate()
    else:
        parser=argparse.ArgumentParser()
        parser.add_argument('name');parser.add_argument('maps',type=int,nargs='+')
        for key,value in dict(cap=3500000,kind=12,items=3,flags=11,gamma=.9975,fine=.27,rate=.961,beam=1,width=550,duration=400,depth=182,phases=5,role=0,trials=195000,guard=2960,side=0,keep=25,loss=.51,bias=.34,tweak=0,minimum=17,parent='').items():
            parser.add_argument('--'+key,type=type(value),default=value)
        opt=parser.parse_args()
        for m in opt.maps:run(opt,m)

