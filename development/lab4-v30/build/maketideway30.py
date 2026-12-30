"""Sparse model-based search, retaining horizon actions on crowded counters.
All state keys depend on the observation and the episode clock only.
"""
from setup30 import *
x=(BUILD/'rail/solve29.cpp').read_text()
def edit(a,b):
    global x
    assert x.count(a)==1,a
    x=x.replace(a,b)
edit('struct Work{',r'''// Three counters previously exceeded the width available in the index.
inline U futureKey(const State& z,int h){
    U v=key(z);
    if(z.items>=65536u){
        unsigned p=z.items;
        int r[3],kinds=0;
        for(int a=0;a<3;a++){
            int elem=p&255,cell=elem%82;
            p>>=8;
            kinds=kinds*3+elem/82;
            int c=0; for(int j=0;j<cell;j++)c+=board[j]==2;
            r[a]=c;
        }
        int tag=65536+27*(r[0]+r[1]*(r[1]-1)/2+r[2]*(r[2]-1)*(r[2]-2)/6)+kinds;
        assert(tag<1048576&&r[0]<r[1]&&r[1]<r[2]);
        v=(v&((1ULL<<34)-1))|(U(tag)<<34);
    }
    return v|(U(h+16)<<54);
}
struct Work{''')
edit('if(h<=H&&where[i]&&u.z.items<65536u){','if(h<=H&&where[i]){')
edit('U mark=key(u.z)|(U(h+16)<<54);','U mark=futureKey(u.z,h);')
edit('if(deadline&&tweak&&','if(deadline&&(tweak&1)&&')
edit('if(p<(chosen?.002f:phase>=2?.022f:.11f))continue;','if(p<(chosen?.001f:phase>=2?.018f:.070f))continue;')
edit('if(chosen&&p<.1f&&phase)q+=.45f;', '''if(chosen&&p<.1f&&phase)q+=.82f;
                // Reserve some capacity for plausible alternatives whose
                // current score is underestimated just outside the graph.
                if(!chosen&&phase>0&&p>.42f&&(a==5||u.hits>66))q+=.195f;''')
edit('void sampleOccupancy(int count,int limit,bool report){',r'''// Replay alternatives from the same states with the actual partner dynamics.
// Roll back the random stream for matched candidate schedules. When one path
// leaks out of our graph, prioritize the branch lip and its successors.
void refresh(int trials,int limit,int pass){
    int revived=0,marked=0;
    for(int i=0;i<trials&&int(bank.size())<limit;i++){
        int j=sampleStart(i%4!=1);
        if(i%4!=0&&!handoffState.empty())j=handoffState[gen()%handoffState.size()].first;
        int g=modeRule<3?modeRule:i%3;
        int delay=gen()%(pass==1?215:370);
        for(int t=0;t<delay&&j&&bank[j].best>=0;t++){
            const auto &u=bank[j];
            State z=u.z;int b=sample_rule(z,g,randf());
            dyn(z,u.best,b);
            int v=findId(z);
            if(!v){
                v=addState(z);
                if(v)bank[v].hits+=95;
                bank[j].hits+=80;revived++;
                break;
            }
            j=v;
        }
        if(!j||bank[j].best<0)continue;
        const auto &base=bank[j];
        unsigned options=legal(base.z);
        if(!options)continue;
        float noise[24];for(auto &x:noise)x=randf();
        int ids[6][25]={},used[6]={};
        float rate[6];float best=-1e5f;
        for(unsigned rem=options;rem;rem&=rem-1){
            int cmd=__builtin_ctz(rem);
            int u=j,reward=0;float prior=base.v;
            for(int step=0;step<24&&u;step++){
                int act=step?bank[u].best:cmd;
                if(act<0)break;
                State z=bank[u].z;
                int b=sample_rule(z,g,noise[step]);
                reward+=dyn(z,act,b);
                int v=findId(z);
                if(!v&&int(bank.size())<limit)v=addState(z);
                if(v)ids[cmd][used[cmd]++]=v;
                bool outside=!v||bank[v].best<0;
                prior=reward-(step+1)*rewardRate+(outside?evaluate(z)-.16f:bank[v].v);
                u=v;
                if(outside)break;
            }
            rate[cmd]=prior;best=max(best,prior);
        }
        for(unsigned rem=options;rem;rem&=rem-1){
            int cmd=__builtin_ctz(rem);
            float deficit=best-rate[cmd];
            for(int k=0;k<used[cmd];k++){
                auto &child=bank[ids[cmd][k]];
                child.hits+=deficit<.084f?8:(deficit<.225f?3:0);
                if(child.best<0){
                    child.hits+=deficit<.31f?48:4;marked++;
                }
            }
        }
    }
    cout<<"refresh "<<pass<<" leaks "<<revived<<" new "<<marked<<" vertices "<<bank.size()<<" time "<<elapsed()<<endl;
}
void sampleOccupancy(int count,int limit,bool report){''')
edit('        expand(target,pass-1);','''        if(pass>1)refresh(12800,base+(budget-base)*(pass-1)/phases+budget/(3*phases),pass);
        expand(target,pass-1);''')
edit('bank[j].hits+=d.step==10?350:72;', 'bank[j].hits+=d.step==10||d.step==14?620:147;')
edit('int h=reports?400:((e%11==0||e%5==1)?100+int(gen()%301):400-int(gen()%9));',
     'int h=reports?400:((e%11==0||e%5==1)?50+int(gen()%351):400-int(gen()%10));')
# Preserve the reported seat in training. Warm-start keys for the opposite
# seat are still useful, with lower priority.
edit('if(d.role<2 && (d.step==6','if(d.role==ownRole && (d.step==6')
edit('if(d.role>=10){','if(d.role>=10){')
edit('State old=t?links','State old=t?links')
(P/'tideway30.cpp').write_text(x,'utf8')

