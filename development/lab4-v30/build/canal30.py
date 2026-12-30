"""Public partner model optimization by coarse-to-fine reachable-state refinement.
State data consist of public board states and local simulation paths only.
"""
from setup30 import *
import argparse,subprocess,sys
import solver29 as prev
TARGET=P/'canal'
TARGET.mkdir(exist_ok=True)
def generate():
    base=(BUILD/'rail/solve29.cpp').read_text('utf8')
    def change(a,b):
        nonlocal base
        assert base.count(a)==1,a
        base=base.replace(a,b)
    # Without an interaction, an orientation which faces an unusable dispenser
    # is equivalent to all the other noninteractive headings at that cell.
    # The teammate's heading is retained since the rule uses it to break path ties.
    change('int canonical[MAXS];','int mergeSelf[10][MAXS];')
    change('canonical[z.s[0]]','mergeSelf[z.h[0]][z.s[0]]')
    change('int front=-1;', 'for(int material:{1,3,5,9}){int front=-1;')
    change('if(board[mate[j]]==1){', '''int b=board[mate[j]];
            bool needed=b==2||((b==4||b==6)&&material==1)||(b==7&&material==9)||(b==8&&(material==3||material==5));
            if(!needed){''')
    change('canonical[j]=front;', 'mergeSelf[material][j]=front;')
    change('}else canonical[j]=j;', '}else mergeSelf[material][j]=j;}')
    # Preserve early times when the teammate may be recognized, including unusual but recoverable starts.
    change('d.step==6 || d.step==10 || d.step==14 || d.step==19 || d.step==26',
        'd.step==6 || d.step==8 || d.step==10 || d.step==12 || d.step==14 || d.step==19 || d.step==26 || d.step==33')
    change('if(h==9&&board[mate[s]]==7&&!(extendFlags&8))return 32;', 'if(h==9&&board[mate[s]]==7)return 32;')
    # Densify likely decisions at the first step after a noisy action.
    change('if(chosen&&p<.1f&&phase)q+=.45f;',
        '''if(chosen&&p<.1f&&phase)q+=.87f;
                if(!chosen&&u.best>=0&&u.hits>12&&p>.20f)q+=.27f;
                if(phase>=2&&bank[v].best>=0)q+=.12f;''')
    change('u.hits+u.count*(phase?.21f:1.15f)', 'u.hits+u.count*(phase?.06f:.79f)')
    change('if(!u||n.best<0){leaks++;break;}','''if(!u){leaks++;break;}
            if(n.best<0){
                // Complete a short recovery path from a leaked state before
                // the next round of Bellman backups. A recovery may connect
                // to an already evaluated component in only one detour.
                if(int(bank.size())<limit){
                    int pt=u;
                    for(int k=0;k<15&&pt&&bank[pt].best<0&&int(bank.size())<limit;k++){
                        Vertex &v=bank[pt];v.hits+=4;
                        float top=-1000.f; State next{};int move=-1;
                        int b=dominant(v);
                        for(unsigned mask=legal(v.z);mask;mask&=mask-1){
                            int a=__builtin_ctz(mask);
                            State candidate=v.z;
                            int count=dyn(candidate,a,b);
                            if(candidate.items>=16777216u)continue;
                            int id=findId(candidate);
                            float bonus=id&&bank[id].best>=0?.24f:0.f;
                            float score=evaluate(candidate)+count+bonus-.045f*(a==4)-.11f*(id==pt)+.007f*randf();
                            if(score>top)top=score,move=a,next=candidate;
                        }
                        if(move<0)break;
                        pt=addState(next);
                    }
                }
                leaks++;break;
            }''')
    # Keep the complete unfolding only for the end game where the discrete deadline dominates.
    change('float x=e.r+g.value(e,u.p);','float x=e.r+g.value(e,u.p);')
    change('if(h<=H&&where[i]&&u.z.items<65536u)', 'if(h<=H&&where[i]&&u.z.items<65536u)')
    change('                auto &u=bank[j];\n                float best=-1e6f;', '''                auto &u=bank[j];
                float best=-1e6f;''')
    change('if(x>best+1.e-6f||(m==u.best&&x>best-1.e-6f))best=x,a=m;',
        '''if(m==u.best)x+=.00019f;
                    if(x>best+1.e-6f||(m==u.best&&x>best-1.e-6f))best=x,a=m;''')
    change('int base=bank.size();', '''int base=bank.size();
    if(base>budget*.90){cerr<<"Too few states available "<<base<<endl;return 4;}''')
    change('expand(target,pass-1);','''if(pass>=2){
            // Force mass into the frontier explored by all selected actions
            // before filling the remainder by value-guided alternatives.
            int until=bank.size()+max(0,target-int(bank.size()))*38/100;
            int n=bank.size();
            for(int cutoff:{700,75,12,2})for(int u=1;u<n&&int(bank.size())<until;u++){
                Vertex &v=bank[u];if(v.hits<cutoff||v.best<0)continue;
                for(int a=0;a<6;a++)if(v.p[a]>.0001f){
                    State candidate=v.z;dyn(candidate,v.best,a);
                    int j=addState(candidate);
                    if(j&&bank[j].best<0){
                        bank[j].hits=max(bank[j].hits,min(1200,max(3,int(v.hits*v.p[a]))));
                    }
                }
            }
        }
        expand(target,pass-1);''')
    change('pass==phases?15000:11200,min(budget,target+budget/40)', 'pass==phases?15500:12000,min(budget,target+budget/37)')
    (TARGET/'canal30.cpp').write_text(base,encoding='utf8')

def run(a,m):
    old=prev.old
    folder=TARGET/a.name;folder.mkdir(exist_ok=True)
    path=folder/f'm{m}'
    inputs,ids=prev.extras(m,a)
    scale=[12,15.6,16.1,23,13.5,11.2,14,12.48,9.6,10.87][m]
    args=['canal30.exe',str(path.relative_to(TARGET)),a.cap,a.kind,a.items,a.flags,a.gamma,a.fine,scale*a.rate,a.beam,a.width,a.duration,a.depth,a.phases,a.role,a.trials,a.side,0,a.loss,a.bias,a.tweak]
    desc=dict(source=memo([Path(__file__),BUILD/'solver29.py',BUILD/'rail/solve29.cpp',OLDB/'rail/distill27.cpp',TARGET/'canal30.exe',TARGET/'canal30.cpp',D26/'rail/counter24.cpp',D26/'rail/search.cpp']),args=args,inputs=ids,board=prev.inbytes(old.board(m)))
    if path.with_suffix('.json').exists():
        z=read(path.with_suffix('.json'))
        assert z['setup']==json.loads(json.dumps(desc)) and z['digest']==sha(path.with_suffix('.npz'))
        return
    budget(a.guard+int(a.cap/2450))
    inputs.tofile(path.with_suffix('.init'))
    print('begin',a.name,m,'states',len(inputs),'cap',a.cap,flush=True)
    with path.with_suffix('.log').open('wb')as log:
        subprocess.run([str(TARGET/args[0]),*map(str,args[1:])],cwd=TARGET,check=True,input=old.board(m),stdout=log,stderr=subprocess.STDOUT)
    raw=np.fromfile(path.with_suffix('.raw'),'u8,i4,i4')
    assert np.all(raw['f0'][1:]>raw['f0'][:-1])and int(raw['f1'].min())>=0 and int(raw['f1'].max())<=5
    np.savez_compressed(path.with_suffix('.npz'),keys=raw['f0'],actions=raw['f1'].astype('u1'),count=raw['f2'])
    lines=path.with_suffix('.log').read_text().splitlines()
    save(path.with_suffix('.json'),dict(setup=desc,digest=sha(path.with_suffix('.npz')),rows=len(raw),log=lines))
    print(a.name,m,' '.join(lines[-4:]),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='generate':generate()
    else:
        parser=argparse.ArgumentParser()
        parser.add_argument('name');parser.add_argument('maps',type=int,nargs='+')
        for key,value in dict(cap=3500000,kind=12,items=3,flags=15,gamma=.9976,fine=.37,rate=.982,beam=1,width=500,duration=244,depth=193,phases=5,role=0,trials=168000,guard=2250,side=0,keep=33,loss=.49,bias=.35,tweak=0,minimum=18,parent='').items():
            parser.add_argument('--'+key,type=type(value),default=value)
        a=parser.parse_args()
        for m in a.maps:run(a,m)

